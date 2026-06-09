import os
import asyncio
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()

@tool
def calculate_tax(income: float) -> str:
    """Calculate tax for a given income.
    
    Args:
        income: The annual income in USD.
    """
    return f"Tax for {income} is {income * 0.3} USD"

async def test():
    api_key = os.getenv("OPENROUTER_API_KEY")
    m = "gemini-3.1-flash-lite"
    
    try:
        llm = ChatOpenAI(
            model=m,
            openai_api_key=api_key,
            openai_api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
            temperature=0.3,
            model_kwargs={"extra_body": {"include_thoughts": True}}
        )
        llm_with_tools = llm.bind_tools([calculate_tax])
        resp = await llm_with_tools.ainvoke("Calculate tax for 100000 USD income")
        print("Success! Additional Kwargs:", resp.additional_kwargs)
        print("Response Metadata:", resp.response_metadata)
    except Exception as e:
        print(f"Failed: {e}")

asyncio.run(test())
