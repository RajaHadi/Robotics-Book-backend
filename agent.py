import json
import logging
import asyncio
from typing import Dict, Any, List
from agents import Agent, Runner, function_tool,RunConfig,OpenAIChatCompletionsModel
from config import GEMINI_API_KEY


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@function_tool
def retrieve_information(query: str) -> str:
    """
    Retrieve information from the knowledge base based on a query.
    Returns a JSON string containing the list of retrieved chunks.
    """
    logger.info(f"Agent retrieving information for query: {query}")
    try:
        # Import here to avoid circular dependencies if any, and as requested
        from retrieve import RAGRetriever
        retriever = RAGRetriever()
        
        # Call the retrieve method which returns a JSON string
        result_json = retriever.retrieve(query, top_k=5)
        return result_json
    except Exception as e:
        logger.error(f"Error in retrieve_information tool: {e}")
        return json.dumps({"error": str(e), "results": []})

from openai import AsyncOpenAI



# Initialize the Agent
# We use the Gemini API Key but point to the OpenAI-compatible endpoint if needed.
# Typically for Gemini via OpenAI SDK, we set api_key=GEMINI_KEY and base_url=GOOGLE_ENDPOINT
# The Agents SDK likely wraps the openai client.
# If the SDK supports 'client' arg, we'd pass a configured client.
# Assuming standard env vars OPENAI_API_KEY/OPENAI_BASE_URL are handled by the SDK if set.

# Note: The user said "Configure Gemini as the underlying reasoning model".
# We'll rely on the environment variables set in config.py (loaded from .env)
# to redirect OpenAI calls to Gemini.

royter_api_key = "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"


# Reference: https://ai.google.dev/gemini-api/docs/openai
external_client = AsyncOpenAI(
    api_key=royter_api_key,
    base_url="https://openrouter.ai/api/v1",
)

tpmodel = OpenAIChatCompletionsModel(
    model="mistralai/devstral-2512:free", openai_client=external_client
)

run_config = RunConfig(
    model=tpmodel, model_provider=external_client, tracing_disabled=True
)


rag_agent = Agent(
    name="RAGAgent",
    instructions=
        "You are a helpful assistant for the book 'Physical AI & Humanoid Robotics'. "
        "You MUST use the `retrieve_information` tool to find answers to user questions. "
        "You MUST cite your sources using the urls provided in the retrieval results. "
        "If the answer is not in the retrieved text, state that you do not know. "
        "Do not answer questions unrelated to the book's content."
    ,
    tools=[retrieve_information],
    model=tpmodel)
async def run_agent(query: str) -> Dict[str, Any]:
    """
    Run the agent with the given query and return the response.
    """
    logger.info(f"Running agent with query: {query}")
    try:
        
        # The run method returns a final result or a stream. 
        # Assuming typical usage: await runner.run(messages=[...]) or similar.
        # Checking SDK patterns: typically runner.run() starts the loop.
        
        # We need to inject the user message.
        # If the SDK follows the Assistant API pattern, we might need a Thread.
        # If it's the "Swarm" style or "Agents" style:
        result = await Runner.run(
            rag_agent, 
            query,
            run_config=run_config
            
            
        )
        
        
        # Parse result to fit response model
        answer = result.final_output if hasattr(result, 'final_output') else ""
        
        # Extract sources from tool calls
        sources = []
        if hasattr(result, 'tool_outputs') and result.tool_outputs:
            for tool_output in result.tool_outputs:
                if tool_output.tool_name == "retrieve_information":
                    try:
                        retrieved_data = json.loads(tool_output.output)
                        for item in retrieved_data.get("results", []):
                            sources.append({
                                "chunk_id": str(item.get("chunk_id", "")),
                                "text": item.get("content", ""),
                                "score": float(item.get("similarity_score", 0.0)),
                                "metadata": {
                                    "url": item.get("url"),
                                    "position": item.get("position")
                                }
                            })
                    except json.JSONDecodeError:
                        logger.warning(f"Could not decode tool output: {tool_output.output}")

        # Basic reasoning extraction (if the SDK exposes it in a standard way)
        reasoning = result.final_output if hasattr(result, 'final_output') else None
        # Placeholder for latency, actual latency should be measured outside run_agent or within
        latency_ms = 0
        
        return {
            "answer": answer,
            "sources": sources,
            "reasoning": reasoning,
            "latency_ms": latency_ms
        }
    except Exception as e:
        import traceback
        logger.error(f"Error running agent: {e}\n{traceback.format_exc()}")
        return {"answer": "An error occurred while processing your request.", "error": str(e)}

if __name__ == "__main__":
    # Simple test
    async def main():
        response = await run_agent("What is a ROS2 node?")
        print(response)
    
    asyncio.run(main())