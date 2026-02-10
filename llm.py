from langchain_openai import ChatOpenAI


llm = ChatOpenAI(
    model="deepseek/deepseek-chat",
    base_url="https://openrouter.ai/api/v1",
    api_key="",
    temperature=0
)
