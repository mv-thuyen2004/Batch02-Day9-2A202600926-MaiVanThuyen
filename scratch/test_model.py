import os
import asyncio
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from dotenv import load_dotenv

load_dotenv()

@tool
def calculate_tax(income: float) -> str:
    """Calculate tax for a given income.
    
    Args:
        income: The annual income in USD.
    """
    return f"Tax for {income} is {income * 0.3} USD"

async def test_two_turns(model_name: str):
    print(f"\n--- Testing model {model_name} (2-turn conversation) ---")
    api_key = os.getenv("OPENROUTER_API_KEY")
    
    try:
        llm = ChatOpenAI(
            model=model_name,
            openai_api_key=api_key,
            openai_api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
            temperature=0.3,
        )
        llm_with_tools = llm.bind_tools([calculate_tax])
        
        # Turn 1
        print("Turn 1: Sending user query...")
        msg1 = HumanMessage(content="Calculate tax for 100000 USD income")
        resp1 = await llm_with_tools.ainvoke([msg1])
        print(f"Turn 1 response content: {resp1.content}")
        print(f"Turn 1 tool calls: {resp1.tool_calls}")
        
        if not resp1.tool_calls:
            print("No tool calls generated. Cannot test 2-turn behavior.")
            return
            
        # Turn 2: Simulate tool execution and sending history back
        print("Turn 2: Sending tool execution response back...")
        tool_call = resp1.tool_calls[0]
        tool_msg = ToolMessage(
            content=calculate_tax.invoke(tool_call["args"]),
            tool_call_id=tool_call["id"]
        )
        
        history = [msg1, resp1, tool_msg]
        resp2 = await llm_with_tools.ainvoke(history)
        print(f"Turn 2 Success! Final response: {resp2.content}")
        
    except Exception as e:
        print(f"Failed: {e}")

async def main():
    await test_two_turns("gemini-3.1-flash-lite")

asyncio.run(main())
