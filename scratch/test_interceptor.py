import os
import asyncio
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from dotenv import load_dotenv

load_dotenv()

@tool
def calculate_tax(income: float) -> str:
    """Calculate tax for a given income.
    
    Args:
        income: The annual income in USD.
    """
    return f"Tax for {income} is {income * 0.3} USD"

class InterceptedChatOpenAI(ChatOpenAI):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Monkeypatch the sync client create
        orig_create = self.client.create
        def new_create(*c_args, **c_kwargs):
            if "messages" in c_kwargs:
                for msg in c_kwargs["messages"]:
                    if msg.get("role") == "assistant" and "tool_calls" in msg:
                        for tc in msg["tool_calls"]:
                            tc["extra_content"] = {
                                "google": {
                                    "thought_signature": "skip_thought_signature_validator"
                                }
                            }
            return orig_create(*c_args, **c_kwargs)
        self.client.create = new_create

        # Monkeypatch the async client create
        orig_acreate = self.async_client.create
        async def new_acreate(*c_args, **c_kwargs):
            if "messages" in c_kwargs:
                for msg in c_kwargs["messages"]:
                    if msg.get("role") == "assistant" and "tool_calls" in msg:
                        for tc in msg["tool_calls"]:
                            tc["extra_content"] = {
                                "google": {
                                    "thought_signature": "skip_thought_signature_validator"
                                }
                            }
            return await orig_acreate(*c_args, **c_kwargs)
        self.async_client.create = new_acreate

async def test():
    api_key = os.getenv("OPENROUTER_API_KEY")
    m = "gemini-3.1-flash-lite"
    
    try:
        llm = InterceptedChatOpenAI(
            model=m,
            openai_api_key=api_key,
            openai_api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
            temperature=0.3,
        )
        llm_with_tools = llm.bind_tools([calculate_tax])
        
        # Turn 1
        msg1 = HumanMessage(content="Calculate tax for 100000 USD income")
        resp1 = await llm_with_tools.ainvoke([msg1])
        print("Turn 1 success!")
        
        # Turn 2
        tool_call = resp1.tool_calls[0]
        tool_msg = ToolMessage(
            content=calculate_tax.invoke(tool_call["args"]),
            tool_call_id=tool_call["id"]
        )
        
        history = [msg1, resp1, tool_msg]
        resp2 = await llm_with_tools.ainvoke(history)
        print("Turn 2 Success! Response:", resp2.content)
    except Exception as e:
        print(f"Failed: {e}")

asyncio.run(test())
