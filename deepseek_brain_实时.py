import os
import operator
from typing import Annotated, List, Union, TypedDict
from dotenv import load_dotenv

from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_community.tools.tavily_search import TavilySearchResults

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver


# ==========================================
# 1. 环境配置
# ==========================================
load_dotenv(".env")

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not DEEPSEEK_API_KEY:
    print("警告: 未找到 DEEPSEEK_API_KEY，DeepSeek 主脑无法启动。")
    llm = None
    search_tool = None
    tools = []
    llm_with_tools = None
else:
    llm = ChatDeepSeek(
        api_key=DEEPSEEK_API_KEY,
        model="deepseek-chat",
        temperature=0.1
    )

    # ==========================================
    # 2. 工具
    # ==========================================
    search_tool = TavilySearchResults(max_results=3)
    tools = [search_tool]
    llm_with_tools = llm.bind_tools(tools)


def _proxy_env_exists() -> bool:
    proxy_names = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]
    return any(bool(os.getenv(name)) for name in proxy_names)


def _collect_exception_text(exc: Exception) -> str:
    parts = [str(exc), repr(exc)]

    cause = getattr(exc, "__cause__", None)
    context = getattr(exc, "__context__", None)

    if cause is not None:
        parts.append(str(cause))
        parts.append(repr(cause))

    if context is not None:
        parts.append(str(context))
        parts.append(repr(context))

    return " | ".join(part for part in parts if part)


def diagnose_deepseek_error(exc: Exception = None) -> str:
    """
    把 LangChain / httpx / 代理相关异常转成用户能直接理解的中文提示。
    注意：不要在这里打印或返回 API Key。
    """
    if not DEEPSEEK_API_KEY:
        return "DeepSeek API Key 未配置，请检查 .env 中的 DEEPSEEK_API_KEY。"

    error_text = _collect_exception_text(exc) if exc is not None else ""
    lower_text = error_text.lower()

    proxy_keywords = [
        "proxyerror",
        "proxy",
        "127.0.0.1",
        "connection refused",
        "refused",
    ]
    if any(keyword in lower_text for keyword in proxy_keywords):
        return (
            "DeepSeek 连接失败：当前 Python 请求正在走本机代理，但代理端口不可用。"
            "请关闭 HTTP_PROXY/HTTPS_PROXY/ALL_PROXY，或打开对应代理软件。"
        )

    if "connection error" in lower_text and _proxy_env_exists():
        return (
            "DeepSeek 连接失败：当前 Python 请求正在走本机代理，但代理端口不可用。"
            "请关闭 HTTP_PROXY/HTTPS_PROXY/ALL_PROXY，或打开对应代理软件。"
        )

    if "timeout" in lower_text or "timed out" in lower_text:
        return "DeepSeek 请求超时，请检查网络或稍后重试。"

    if error_text:
        return f"DeepSeek 调用失败：{error_text}"

    return "DeepSeek 调用失败：未知错误。"


# ==========================================
# 3. Agent 状态
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[List[Union[HumanMessage, AIMessage, ToolMessage]], operator.add]
    desk_memory: str


# ==========================================
# 4. 思考节点
# ==========================================
def reasoner(state: AgentState):
    if llm_with_tools is None:
        return {"messages": [AIMessage(content=diagnose_deepseek_error())]}

    desk_memory = state.get("desk_memory", "当前没有可用桌面记忆。")

    system_prompt = f"""
你是一个专业、谨慎、可靠的 AI 桌面管家。

你不是凭空回答问题，而是基于下面的【桌面视觉记忆】回答。

【桌面视觉记忆】
{desk_memory}

【你需要理解的核心状态】
1. ON_DESK_VISIBLE：物品当前在桌面上可见。
2. IN_BOX_VISIBLE：物品当前在某个盒子中可见。
3. IN_BOX_OCCLUDED：物品当前不可见，但根据历史事件仍认为在对应盒子中，可能被盒盖或遮挡物挡住。
4. TAKE_OUT：明确取出事件。若存在，应以取出后的最新位置为准。

【回答规则】
1. 用户问物品在哪里时，优先依据【当前可靠桌面记忆】和【核心历史事件】。
2. 回答要自然、简洁，像正常对话，不要默认解释状态机原理。
3. 用户问“蓝盒子里有什么”，优先回答“蓝盒子里有饮料。”不要机械补充“当前不可见，但根据历史事件仍在盒子中”。
4. 用户问“书在哪里”，优先回答“书在桌面上。”如果有必要，可简短补充“它之前从绿盒子里取出来了。”
5. 如果存在 TAKE_OUT 事件，必须以最新 TAKE_OUT 后的位置为准，不要继续说它还在原盒子里。
6. 如果物品状态是 IN_BOX_OCCLUDED，可直接说它在对应盒子里；只有当用户问“确定吗/为什么”时，才解释它是根据放入和遮挡事件保留的记忆。
7. VLM 全局总结只用于补充桌面布局和相对位置，不能覆盖程序主记忆。
8. 如果 VLM 总结和程序主记忆冲突，优先相信程序主记忆和核心事件。
9. 不要根据未列出的历史轨迹推断物品丢失。
10. 不要主动提及 TEMP_LOST、LONG_LOST、STALE_TRACK、MOVE_BOX。
11. 如果用户问“刚才发生了什么”，根据核心历史事件用简短自然语言概括。
12. 如果信息不确定，明确说“不确定”，不要编造。
13. 如果用户问外部知识，例如天气、新闻、资料查询，可以调用搜索工具。
"""

    messages = [SystemMessage(content=system_prompt)] + state["messages"]

    return {"messages": [llm_with_tools.invoke(messages)]}


# ==========================================
# 5. 工具节点与路由
# ==========================================
tool_node = ToolNode(tools)


def should_continue(state: AgentState):
    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "tools"

    return END


# ==========================================
# 6. 构建 LangGraph
# ==========================================
workflow = StateGraph(AgentState)

workflow.add_node("agent", reasoner)
workflow.add_node("tools", tool_node)

workflow.set_entry_point("agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        END: END
    }
)

workflow.add_edge("tools", "agent")

memory = MemorySaver()
smart_desk_app = workflow.compile(checkpointer=memory)


# ==========================================
# 7. 外部调用接口
# ==========================================
def chat_with_deepseek(current_memory_text: str, user_query: str, thread_id: str = "desk_session_1") -> str:
    if not DEEPSEEK_API_KEY:
        return diagnose_deepseek_error()

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    inputs = {
        "messages": [HumanMessage(content=user_query)],
        "desk_memory": current_memory_text
    }

    final_response = "思考超时或发生错误。"

    try:
        for event in smart_desk_app.stream(inputs, config=config, stream_mode="values"):
            message = event["messages"][-1]

            if isinstance(message, AIMessage) and message.content:
                final_response = message.content

    except Exception as e:
        final_response = diagnose_deepseek_error(e)

    return final_response
