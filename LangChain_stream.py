# ============================================================
# LangChain 流式输出：让模型回复一个字一个字地显示出来
#
# 运行前准备：
#   1. pip install -U langchain langchain-deepseek
#   2. 设置环境变量 DEEPSEEK_API_KEY
# ============================================================

from langchain.agents import create_agent            # 创建 Agent（智能体）
from langchain.chat_models import init_chat_model    # 统一入口，用来创建各家大模型
from langchain_core.messages import HumanMessage     # 把“用户说的话”包装成消息对象

# ------------------------------------------------------------
# 第一步：创建大模型对象
# ------------------------------------------------------------
model = init_chat_model(
    model="deepseek-flash",                          # 用哪个模型
    model_provider="deepseek",                       # 它属于哪家公司
                                                     # 不写的话 LangChain 只能靠名字猜，
                                                     # 猜不中会报 "Unable to infer model provider"
    extra_body={"thinking": {"type": "disabled"}},   # 关闭思考过程，只要最终回答
)

# ------------------------------------------------------------
# 第二步：创建 Agent
# Agent = 大模型 + 工具 + 人设，它会根据情况自己决定怎么回答
# ------------------------------------------------------------
agent = create_agent(
    model=model,                                     # 上一步创建好的模型
    tools=[],                                        # 工具列表。空列表 = 纯聊天，不调任何工具
    system_prompt="你是可爱的助手, 请用温柔的语气与用户对话",   # 给模型定人设
)

# ------------------------------------------------------------
# 第三步：准备输入
# 必须固定是这个格式：{"messages": [一条条消息]}
# HumanMessage 表示用户说的话；模型说的对应是 AIMessage
# ------------------------------------------------------------
inputs = {"messages": [HumanMessage(content="你好，给我讲一个故事，150字")]}

# ------------------------------------------------------------
# 第四步：流式接收并打印
# agent.stream() 返回一个生成器，for 循环一次就拿到一小块
# ------------------------------------------------------------
for chunk in agent.stream(
    inputs,                     # 上面准备好的输入
    stream_mode="messages",     # 关键参数：按“字”推送，而不是按“步骤”推送
                                # 想做出打字机效果，必须用这个模式
    version="v2",               # 返回格式版本。v2 返回“信封”结构：
                                # {"type": ..., "data": ...}，是官方推荐写法
):

    # chunk 是一个字典（信封）。type 字段说明这块数据是什么
    # 只有 "messages" 类型才是模型吐出的文字，其他类型直接跳过
    if chunk["type"] == "messages":

        # 从信封的 data 里拆出两个东西：
        #   token    —— 这一小块内容，通常只有一两个字，也可能是空的
        #   metadata —— 附加信息，比如它是哪个节点产生的
        token, metadata = chunk["data"]

        # token.text     取纯文本。用 content_blocks 会把类型标记也打出来
        # end=""         默认 print 会自动换行，改成空串才能连成一句话
        # flush=True     强制立刻输出。不加的话 Python 会攒一批再显示，
        #                看起来就不像流式了
        print(token.text, end="", flush=True)

# 整段回复结束后，统一换一次行
# 注意：这行在 for 循环外面，只执行一次
print()
