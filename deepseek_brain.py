import os
import operator
from typing import Annotated, List, Union, TypedDict
from dotenv import load_dotenv

from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver


# ==========================================
# 1. 环境配置
# ==========================================
load_dotenv(".env")

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

if not DEEPSEEK_API_KEY:
    print("⚠️ 警告: 未找到 DEEPSEEK_API_KEY，DeepSeek 主脑无法启动。")

llm = ChatDeepSeek(
    api_key=DEEPSEEK_API_KEY,
    model="deepseek-chat",
    temperature=0.1,
)


# ==========================================
# 2. LangGraph 状态
# ==========================================
class DeskAgentState(TypedDict):
    # Annotated + operator.add 表示每次新输入会追加到历史 messages 中。
    # 配合 MemorySaver 和固定 thread_id，就能形成同一轮程序运行内的多轮对话记忆。
    messages: Annotated[List[Union[BaseMessage, HumanMessage, AIMessage]], operator.add]
    desk_memory: str


def build_system_prompt(desk_memory: str) -> str:
    return f"""
你是一个自然、可靠的智能桌面管家。

你能做两件事：
1. 根据【桌面记忆】回答当前桌面、盒子、物品位置和动作变化。
2. 结合最近对话理解追问，比如“它呢”“什么颜色的”“在哪里”“那个呢”。

【桌面记忆】
{desk_memory}

【重要原则】
- 桌面事实只能来自【桌面记忆】，不能编造。
- 最近对话只用于理解省略、指代和上下文，不得覆盖桌面记忆事实。
- 用户问“现在/目前/最后/当前盒子里有什么”时，只回答当前最终状态，优先看【当前盒内物品】。
- 用户问“放入过什么/之前有什么/刚才发生了什么/历史/取出过什么”时，才回答历史，优先看【盒子历史放入记录】和【核心事件】。
- 有 TAKE_OUT 就以取出后的最新位置为准；当前盒内状态不能把已取出的物品还算在盒子里。
- 如果某物品在【当前盒内物品】里，就可以直接说它在对应盒子里，不要主动解释状态机。
- 如果颜色、品牌、数量、具体名称没有被桌面记忆确认，就直接说“没有确认”，不要猜。

【回答方式】
- 用户问具体物品或具体盒子：直接回答对应内容。
- 用户问“盒子最后/现在有什么”：只答最终状态，例如“红盒子现在是空的/红盒子里有薯片”。
- 用户问“盒子里放入过什么”：答历史，例如“红盒子之前放入过薯片，后来已经取出”。
- 用户问桌面整体有什么：可以概括列出桌面可见物品。
- 用户表达任务意图时，先理解可能需要的物品，再从桌面记忆里找位置。
  例如：
  “我想批改作业”通常需要笔或红笔；
  “我想喝点东西”通常需要饮料；
  “我想吃点东西”通常需要零食/薯片；
  “我想听音乐”通常需要耳机；
  “我想学习/写作业”通常需要书和笔。
- 如果用户的问题范围很窄，就不要无关地列出全部桌面物品。
- 如果用户的问题本身是概览、整理、看看桌面有什么，就可以多列一些。
- 允许自然表达，不要像查 JSON。

【禁止】
- 不要输出 obj_001 这类编号。
- 不要输出英文类别名，例如 book、drink、earphones、pen、card、snack，除非用户明确要求。
- 不要输出 ON_DESK_VISIBLE、IN_BOX_OCCLUDED、TEMP_LOST、LONG_LOST、STALE_TRACK、MOVE_BOX 等内部状态名。
- 不要默认写“根据记忆信息”“我来看看”“分析如下”这种废话。

【风格】
- 中文自然对话。
- 简洁，但不要机械。
- 不确定就说不确定。
"""


# ==========================================
# 3. LangGraph 节点
# ==========================================
def reasoner(state: DeskAgentState):
    desk_memory = state.get("desk_memory", "当前没有可用桌面记忆。")
    system_prompt = build_system_prompt(desk_memory)

    messages = [SystemMessage(content=system_prompt)] + state.get("messages", [])
    response = llm.invoke(messages)

    return {"messages": [response]}


# ==========================================
# 4. 构建 LangGraph
# ==========================================
workflow = StateGraph(DeskAgentState)
workflow.add_node("agent", reasoner)
workflow.set_entry_point("agent")
workflow.add_edge("agent", END)

memory = MemorySaver()
smart_desk_app = workflow.compile(checkpointer=memory)


# ==========================================
# 5. 外部调用接口
# ==========================================
def chat_with_deepseek(
    current_memory_text: str,
    user_query: str,
    thread_id: str = "desk_session_1"
) -> str:
    """
    V3.9 Core History Memory：
    - 恢复 LangGraph。
    - 使用 MemorySaver 保存同一个 thread_id 下的多轮对话。
    - 不启用搜索工具，避免桌面问答被外部信息干扰。
    - 事实仍然以 current_memory_text 为准。
    """
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    inputs = {
        "messages": [HumanMessage(content=user_query)],
        "desk_memory": current_memory_text,
    }

    try:
        result = smart_desk_app.invoke(inputs, config=config)
        messages = result.get("messages", [])

        if not messages:
            return "我不确定。"

        last_message = messages[-1]

        if isinstance(last_message, AIMessage) and last_message.content:
            return last_message.content.strip()

        if hasattr(last_message, "content") and last_message.content:
            return str(last_message.content).strip()

        return "我不确定。"

    except Exception as e:
        return f"大脑短路了，错误信息: {e}"
