import os
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner, RunConfig, function_tool, OpenAIChatCompletionsModel

# --- Load environment variables ---
load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    raise ValueError("⚠ GEMINI_API_KEY missing! Add it in your .env file.")

# --- Setup Gemini client (OpenAI-compatible) ---
gemini_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai"  # ✅ Gemini's OpenAI-compatible endpoint
)

# --- Inventory (Simple Store) ---
inventory = []

# --- Tools for the Agent ---
@function_tool
def add_item(item: str, quantity: int):
    """Add a new item to the inventory with quantity."""
    inventory.append({"item": item, "quantity": quantity})
    return f"✅ Added {quantity} {item}(s) to inventory."

@function_tool
def list_items():
    """List all items in the inventory."""
    if not inventory:
        return "📦 Inventory is empty."
    return "\n".join([f"{x['item']} - {x['quantity']}" for x in inventory])

@function_tool
def remove_item(item: str):
    """Remove an item completely from the inventory."""
    global inventory
    inventory = [x for x in inventory if x["item"].lower() != item.lower()]
    return f"❌ Removed {item} from inventory."

# --- Define Agent ---
inventory_agent = Agent(
    name="Inventory Agent",
    model=OpenAIChatCompletionsModel(
        model="gemini-1.5-flash",         # ✅ model name
        openai_client=gemini_client      # ✅ client instead of api_key/base_url directly
    ),
    instructions="You are an inventory manager. Help the user manage their store items.",
    tools=[add_item, list_items, remove_item],
)

# --- Main Run ---
async def main():
    runner = Runner()
    
    queries = [
        "Add 5 Laptops",
        "Add 3 Phones",
        "Show me all items",
        "Remove Laptops",
        "Show me all items again"
    ]
    
    for q in queries:
        print(f"\n📝 User: {q}")
        result = await runner.run(inventory_agent, input=q)

        print(f"🤖 Agent: {result.final_output}")

if __name__ == "__main__":
    asyncio.run(main())
