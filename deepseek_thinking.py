from langchain.chat_models import init_chat_model

# 1. 初始化模型
model = init_chat_model(
    model="deepseek-flash",
    extra_body={"thinking":{"type":"disabled"}} # 禁用思考过程
)

# 2. 调用模型
response = model.invoke("你好")

print(response)
