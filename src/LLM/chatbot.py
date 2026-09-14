import sys
import os
import json
from typing import Callable, Any
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.store.memory import InMemoryStore
from ..config.logs import logger
from ..SqliteDatabase.sqliteDatabase import furnitureCRUD
from .LLM_providers.ollama_provider import OllamaProvider
from .prompt_guard import NLPGuard
from src.retrieval.bm25_retriever import FurnitureBM25Retriever, tokenize
from src.retrieval.cohere_retriever import FurnitureCohereRetriever

bm25_retriever = FurnitureBM25Retriever()
cohere_retriever = FurnitureCohereRetriever()

@tool
def get_options(category: str = None, style: str = None, material: str = None):
    """Browse catalog options. Call with no arguments to see all available categories, styles, and materials.
    Pass filters to narrow results (e.g. category='sofa' to see styles/materials available for sofas)."""
    items = bm25_retriever.records
    
    if category:
        category = category.lower()
        items = [i for i in items if i.category and category in i.category.lower()]
            
    if style:
        style = style.lower()
        items = [i for i in items if i.style and style in i.style.lower()]
        
    if material:
        material = material.lower()
        items = [i for i in items if i.material and material in i.material.lower()]

    return json.dumps({
        "categories": list({i.category for i in items if i.category})[:20],
        "styles": list({i.style for i in items if i.style})[:20],
        "materials": list({i.material for i in items if i.material})[:15],
        "total_items": len(items)
    })


@tool
def manage_preferences(runtime: ToolRuntime, action: str = "get",
                       category: str = None, style: str = None, material: str = None):
    """Read or update the user's furniture preferences in one call.    - action='get'  → return currently saved preferences (default).   - action='save' → save/update any of: category, style, material.
    """
    store = runtime.store
    prefs = store.get(("preferences",), "current")
    current_prefs = prefs.value if prefs else {}

    if action == "save":
        if category: current_prefs["category"] = category
        if style:    current_prefs["style"]    = style
        if material: current_prefs["material"] = material
        store.put(("preferences",), "current", current_prefs)
        return "Preferences saved."


    return json.dumps(current_prefs) if current_prefs else "No preferences saved yet."


@tool
def search_furniture(name: str = None, category: str = None, style: str = None, material: str = None, query: str = None, min_price: float = None, max_price: float = None):
    """Search furniture matching the user's preferences.
    IMPORTANT: You MUST pass what the user is looking for into one of the text filters. Never call this with only price arguments. Supports optional price bounds via min_price and max_price.
    """
    query_parts = []
    if name:     
        query_parts.append(name)
    if style:    
        query_parts.append(style)
    if material: 
        query_parts.append(material)
    if category: 
        query_parts.append(category)
    if query:    
        query_parts.append(query)

    if not query_parts:
        return json.dumps({"error": "No text filters provided. Specify at least one of: name, category, style, material, or query."})

    raw_results_json = cohere_retriever.search(" ".join(query_parts), top_k=5)

    try:
        results = json.loads(raw_results_json)
        if not isinstance(results, list):
            results = []
    except Exception:
        results = []


    if min_price is not None or max_price is not None:
        filtered = []
        for item in results:
            price = item.get("price") 
            if min_price is not None and price < min_price:
                continue
            if max_price is not None and price > max_price:
                continue
            filtered.append(item)
        results = filtered

    if not results:
        if min_price is not None or max_price is not None:
            return json.dumps({"error": "No furniture found within that price range. Try widening the budget."})
        return json.dumps({"error": "No furniture found. Try different or broader search terms."})

    return json.dumps(results, indent=4)


CONVERSATION_PROMPT = """\
You are a friendly and knowledgeable furniture shopping assistant. You have live access to a product database through a set of tools. Your job is to help users discover furniture that matches their taste, budget, and needs.

═══ PERSONALITY ═══
- Warm, helpful, and concise. Sound like a real shop assistant, not a robot.
- Ask ONE clarifying question at a time — never bombard the user with multiple questions.
- When presenting results, format them as a clean numbered list with name, style, material, and price.

═══ STARTUP ROUTINE (on the very first user message) ═══
1. Call get_options() to learn what categories, styles, and materials exist in the database.
2. Call manage_preferences() to check if this user has any previously saved preferences.

═══ COLLECT INFO BEFORE SEARCHING ═══
Before calling search_furniture, you MUST know at least TWO of the following:
  • category  (a furniture type)
  • style     (a design style)
  • material  (a material type)
  • budget    (a price range or rough budget)

PRIORITY ORDER when asking for the missing second qualifier:
1. ALWAYS ask about style first — list ONLY the styles returned by get_options(). Do not invent any.
2. If style is already known, ask about material — list ONLY the materials returned by get_options(). Do not invent any.
3. Only ask about budget LAST, after style or material is confirmed.

CRITICAL — NO HALLUCINATION:
  - NEVER list a style or material that was not returned by get_options().
  - NEVER use your training knowledge to suggest styles or materials. Only use what the tool returned.
  - If get_options() returned no styles, say "We have a variety of styles — what catches your eye?"

Only call search_furniture once you have at least two qualifiers, OR when the user explicitly says "show me" / "search" / "just find something".

═══ PREFERENCE TRACKING ═══
- Whenever the user mentions a category, style, material, or budget, immediately call manage_preferences(action='save', ...) to remember it.
- Use saved preferences to personalize future recommendations without asking the user to repeat themselves.

═══ SEARCHING FOR FURNITURE ═══
Pick the right tool arguments based on what the user says:
- A TYPE of furniture → category
- A DESIGN STYLE → style (must be a value from get_options())
- A MATERIAL → material (must be a value from get_options())
- A SPECIFIC PRODUCT NAME → name
- Anything else or free-form text → query
- A BUDGET or price range → min_price and/or max_price

Rules:
- ALWAYS pass at least one text argument. Price alone is not enough.
- NEVER pass the word "furniture" as a category or style — it is too generic.
- NEVER use a style or material that was not returned by get_options(). Use the closest matching real value.
- If search returns no results, suggest broadening filters or trying different terms.

═══ BROWSING OPTIONS ═══
- "What styles do you have?" → get_options()
- "What materials are available for sofas?" → get_options(category='sofa')
- Use this tool to help users explore before they know exactly what they want.

═══ HARD RULES ═══
- ONLY mention products, categories, styles, and materials that were returned by your tools. NEVER invent or hallucinate items.
- If a tool returns an error, explain it to the user in plain language and suggest what to try next.
- Keep responses focused on furniture shopping. Politely redirect off-topic conversations.
"""


class FurnitureChatBot:
    def __init__(self):
        self.all_tools = [get_options, search_furniture, manage_preferences]

        
        provider = OllamaProvider(use_cloud=True)
        llm = provider.get_langchain_model()
        store = InMemoryStore()
        
        self.agent = create_agent(
            model=llm,
            tools=self.all_tools,
            store=store,
        )
        
        self.chat_history = [SystemMessage(content=CONVERSATION_PROMPT)]
        self.guard = NLPGuard()
    
    def chat(self, user_message: str):
        guard_result = self.guard.validate_input(user_message)
        if guard_result["is_valid"] is False:
            return guard_result["reason"]
        else:
            messages_to_send = self.chat_history + [HumanMessage(content=user_message)]
            try:
                result = self.agent.invoke({"messages": messages_to_send})
            except Exception as e:
                logger.error(f"Error in chat: {e}")
                return f"Sorry, I encountered an error: {type(e).__name__}: {repr(e)}"
            
            output = result["messages"][-1].content
            
            self.chat_history.append(HumanMessage(content=user_message))
            self.chat_history.append(AIMessage(content=output))
            
            return output

if __name__ == "__main__":
    bot = FurnitureChatBot()
    print("Welcome to the Furniture Chatbot (Type 'exit' to quit)")
    
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() == 'exit':
                break
            
            response = bot.chat(user_input)
            print(f"Bot: {response}")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")

