#!/usr/bin/env python3
"""
Simple Agent: GitHub + Notion + YouTube Transcript
"""

import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from typing import Dict, List, Optional, Any
import httpx
from youtube_transcript_api import YouTubeTranscriptApi
import re
import json

# LangChain imports
from langchain_cerebras.chat_models import ChatCerebras
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain.tools import Tool, StructuredTool
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.outputs import ChatResult
from langchain_core.callbacks.manager import CallbackManagerForLLMRun, AsyncCallbackManagerForLLMRun
from pydantic import BaseModel, Field


# ============================================================================
# LLM WRAPPER
# ============================================================================

class CerebrasLLMWrapper(BaseChatModel):
    llm: Optional[ChatCerebras] = None
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **kwargs):
        if 'llm' not in kwargs:
            kwargs['llm'] = ChatCerebras(model="llama3.1-8b", temperature=0.7, max_tokens=1024)
        super().__init__(**kwargs)
    
    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None,
                  run_manager: Optional[CallbackManagerForLLMRun] = None, **kwargs) -> ChatResult:
        clean_kwargs = {k: v for k, v in kwargs.items() 
                       if k not in ['response_format', 'tools', 'tool_choice']}
        return self.llm._generate(messages, stop=stop, run_manager=run_manager, **clean_kwargs)
    
    async def _agenerate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None,
                        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None, **kwargs) -> ChatResult:
        clean_kwargs = {k: v for k, v in kwargs.items() 
                       if k not in ['response_format', 'tools', 'tool_choice']}
        return await self.llm._agenerate(messages, stop=stop, run_manager=run_manager, **clean_kwargs)
    
    @property
    def _llm_type(self) -> str:
        return "cerebras_wrapper"
    
    @property
    def _identifying_params(self) -> Dict:
        return {"model": "llama3.1-8b"}


# ============================================================================
# MCP CLIENT with SSE Support
# ============================================================================

class MCPClient:
    """MCP client with proper SSE and session handling."""
    
    def __init__(self, server_url: str):
        self.server_url = server_url.rstrip('/')
        self.session_initialized = False
        self.request_id = 0
        # Configure httpx client to follow redirects for POST requests
        self.client = httpx.AsyncClient(timeout=30.0, follow_redirects=True)
    
    def _parse_sse_response(self, text: str) -> Optional[Dict]:
        """Parse SSE format response."""
        lines = text.strip().split('\n')
        for line in lines:
            if line.startswith('data: '):
                try:
                    return json.loads(line[6:])  # Remove 'data: ' prefix
                except json.JSONDecodeError:
                    continue
        return None
    
    async def initialize_session(self):
        """Initialize MCP session."""
        if self.session_initialized:
            return True
        
        try:
            self.request_id += 1
            payload = {
                "jsonrpc": "2.0",
                "id": self.request_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "simple-agent",
                        "version": "1.0.0"
                    }
                }
            }
            
            print("🔧 Initializing MCP session...")
            response = await self.client.post(
                self.server_url,
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            # Print raw response and status code for debugging
            print(f"Raw response: {response.text}")
            print(f"Status code: {response.status_code}")
            
            if response.status_code == 200:
                result = self._parse_sse_response(response.text)
                if result and 'result' in result:
                    # Send initialized notification
                    self.request_id += 1
                    notify_payload = {
                        "jsonrpc": "2.0",
                        "method": "notifications/initialized"
                    }
                    await self.client.post(
                        self.server_url,
                        json=notify_payload,
                        headers={"Content-Type": "application/json"}
                    )
                    
                    self.session_initialized = True
                    print("✅ MCP session initialized")
                    return True
            
            print("❌ Failed to initialize session")
            return False
            
        except Exception as e:
            print(f"❌ Session initialization error: {e}")
            return False
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Call an MCP tool with proper session handling."""
        # Ensure session is initialized
        if not self.session_initialized:
            if not await self.initialize_session():
                return "Error: Failed to initialize MCP session"
        
        try:
            self.request_id += 1
            payload = {
                "jsonrpc": "2.0",
                "id": self.request_id,
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": arguments
                }
            }
            
            response = await self.client.post(
                self.server_url,
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code != 200:
                return f"HTTP Error {response.status_code}: {response.text[:200]}"
            
            # Parse SSE response
            result = self._parse_sse_response(response.text)
            
            if not result:
                return f"Error: Could not parse response: {response.text[:200]}"
            
            # Handle error
            if 'error' in result:
                error_msg = result['error'].get('message', str(result['error']))
                
                # If session error, reset and retry once
                if 'session' in error_msg.lower() or 'initialization' in error_msg.lower():
                    self.session_initialized = False
                    print("🔄 Session expired, reinitializing...")
                    if await self.initialize_session():
                        return await self.call_tool(tool_name, arguments)
                
                return f"MCP Error: {error_msg}"
            
            # Handle success
            if 'result' in result:
                res_data = result['result']
                
                # Handle different result formats
                if isinstance(res_data, dict):
                    if 'content' in res_data:
                        content = res_data['content']
                        if isinstance(content, list) and len(content) > 0:
                            # Extract text from content array
                            texts = []
                            for item in content:
                                if isinstance(item, dict) and 'text' in item:
                                    texts.append(item['text'])
                                else:
                                    texts.append(str(item))
                            return '\n'.join(texts)
                        return str(content)
                    return json.dumps(res_data, indent=2)
                return str(res_data)
            
            return f"Unexpected response format: {json.dumps(result, indent=2)}"
            
        except Exception as e:
            return f"Error calling MCP tool: {str(e)}"


# ============================================================================
# MAIN AGENT
# ============================================================================

class SimpleAgent:
    def __init__(self):
        load_dotenv()
        self.llm = None
        self.mcp_server_url = os.getenv("MCP_SERVER_URL", "http://localhost:8080")
        self.mcp_client = None
        self.agent_executor = None
    
    def initialize(self):
        """Initialize all components."""
        print("🚀 Initializing Agent...\n")
        
        # LLM
        if not os.getenv("CEREBRAS_API_KEY"):
            print("❌ CEREBRAS_API_KEY not found")
            return False
        self.llm = CerebrasLLMWrapper()
        print("✅ LLM ready")
        
        # MCP Client
        self.mcp_client = MCPClient(self.mcp_server_url)
        print(f"✅ MCP Server URL: {self.mcp_server_url}")
        
        return True
    
    def _clean_input(self, input_str: str) -> str:
        """Clean the input string from common LLM formatting issues."""
        # Remove common prefixes like "query string =", "username =", etc.
        input_str = re.sub(r'^(query string|username|query|owner_repo|video_url_or_id)\s*=\s*', '', input_str, flags=re.IGNORECASE)
        # Remove quotes
        input_str = input_str.strip('"\'')
        return input_str.strip()
    
    def create_tools(self) -> List[Tool]:
        """Create all tools as LangChain Tools."""
        tools = []
        
        # NOTION TOOLS
        async def notion_search(query: str) -> str:
            """Search Notion."""
            query = self._clean_input(query)
            return await self.mcp_client.call_tool("notion_search", {"query": query})
        
        async def notion_create(db_id: str, title: str, content: str = "") -> str:
            """Create Notion page."""
            return await self.mcp_client.call_tool("notion_create", {
                "db_id": db_id,
                "title": title,
                "content": content
            })
        
        tools.extend([
            Tool(
                name="notion_search",
                description="Search Notion. Input: search query",
                func=lambda q: asyncio.run(notion_search(q)),
                coroutine=notion_search
            ),
            Tool(
                name="notion_create",
                description="Create Notion page. Input: db_id|title|content",
                func=lambda args: asyncio.run(self._parse_and_create_notion(args)),
                coroutine=lambda args: self._parse_and_create_notion(args)
            )
        ])
        
        # GITHUB TOOLS
        async def github_list(username: str) -> str:
            """List GitHub repos for user."""
            username = self._clean_input(username)
            return await self.mcp_client.call_tool("github_list", {"username": username})
        
        async def github_search(query: str) -> str:
            """Search GitHub repos."""
            query = self._clean_input(query)
            return await self.mcp_client.call_tool("github_search", {"query": query})
        
        async def github_info(owner_repo: str) -> str:
            """Get GitHub repo info."""
            owner_repo = self._clean_input(owner_repo)
            return await self.mcp_client.call_tool("github_info", {"owner_repo": owner_repo})
        
        tools.extend([
            Tool(
                name="github_list",
                description="List user repos. Input: username",
                func=lambda u: asyncio.run(github_list(u)),
                coroutine=github_list
            ),
            Tool(
                name="github_search",
                description="Search GitHub repos. Input: search query",
                func=lambda q: asyncio.run(github_search(q)),
                coroutine=github_search
            ),
            Tool(
                name="github_info",
                description="Get repo info. Input: owner/repo",
                func=lambda r: asyncio.run(github_info(r)),
                coroutine=github_info
            )
        ])
        
        # YOUTUBE TOOLS
        async def youtube_transcript(video_url_or_id: str) -> str:
            """Get YouTube transcript."""
            video_url_or_id = self._clean_input(video_url_or_id)
            return await self.mcp_client.call_tool("youtube_transcript", {"video_url_or_id": video_url_or_id})
        
        tools.append(
            Tool(
                name="youtube_transcript",
                description="Get YouTube transcript. Input: video URL or ID",
                func=lambda v: asyncio.run(youtube_transcript(v)),
                coroutine=youtube_transcript
            )
        )
        
        return tools
    
    async def _parse_and_create_notion(self, args: str) -> str:
        """Parse arguments and create Notion page."""
        try:
            # Try to parse as JSON first
            if args.startswith('{'):
                data = json.loads(args)
                return await self.mcp_client.call_tool("notion_create", data)
            
            # Otherwise parse as pipe-separated
            parts = args.split('|', 2)
            if len(parts) < 2:
                return "Error: Need at least db_id|title"
            
            db_id = parts[0].strip()
            title = parts[1].strip()
            content = parts[2].strip() if len(parts) > 2 else ""
            
            return await self.mcp_client.call_tool("notion_create", {
                "db_id": db_id,
                "title": title,
                "content": content
            })
        except Exception as e:
            return f"Error parsing arguments: {str(e)}"
    
    async def setup_agent(self):
        """Setup agent."""
        # Initialize MCP session
        print("\n🔌 Connecting to MCP server...")
        if not await self.mcp_client.initialize_session():
            print("❌ Failed to connect to MCP server")
            return False
        
        tools = self.create_tools()
        if not tools:
            print("❌ No tools available")
            return False
        
        template = """Answer questions using available tools. Only use tools when you need to search Notion, GitHub, or get YouTube transcripts. For general knowledge questions, answer directly without using tools.

Available tools:
{tools}

Use this format:
Question: the input question
Thought: think about what to do
Action: the tool to use (one of [{tool_names}])
Action Input: just the input value, nothing else
Observation: the result from the tool
... (you can repeat Thought/Action/Observation as needed)
Thought: I now know the final answer
Final Answer: the final answer to the original question

IMPORTANT RULES:
- For general knowledge questions, answer directly without using tools
- Action Input should be ONLY the actual value (URL, username, query, etc.), NOT a description
- For youtube_transcript: you MUST have the actual YouTube URL or video ID from the user
- If the user doesn't provide required information (like a video URL), ask them for it in your Final Answer
- Use tools ONLY when you have all the required information

Examples:
- Good: Action Input: https://youtube.com/watch?v=dQw4w9WgXcQ
- Bad: Action Input: the video URL or ID
- Good: Action Input: torvalds
- Bad: Action Input: username

Begin!

Question: {input}
Thought: {agent_scratchpad}"""

        prompt = PromptTemplate.from_template(template)
        agent = create_react_agent(self.llm, tools, prompt)
        
        self.agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=5
        )
        
        print(f"\n✅ Agent ready with {len(tools)} tools!\n")
        return True
    
    async def run(self, query: str):
        """Run agent."""
        try:
            result = await self.agent_executor.ainvoke({"input": query})
            return result
        except Exception as e:
            return {"output": f"Error: {e}"}


# ============================================================================
# MAIN
# ============================================================================

async def main():
    agent = SimpleAgent()
    
    if not agent.initialize():
        print("❌ Initialization failed")
        return
    
    if not await agent.setup_agent():
        print("❌ Agent setup failed")
        return
    
    print("📝 Example commands (with actual values):")
    print("\n🔍 Notion:")
    print("  • search notion for meetings")
    print("  • create notion page abc123|My Meeting Notes|Today we discussed...")
    print("\n💻 GitHub:")
    print("  • list github repos for torvalds")
    print("  • search github for python machine learning")
    print("  • get github info torvalds/linux")
    print("\n🎥 YouTube:")
    print("  • get transcript for https://youtube.com/watch?v=dQw4w9WgXcQ")
    print("  • get youtube transcript dQw4w9WgXcQ")
    print("\n⚠️  IMPORTANT: You must provide actual values (URLs, usernames, etc.)")
    print("    Bad: 'give me video transcript of youtube video'")
    print("    Good: 'get transcript for https://youtube.com/watch?v=VIDEO_ID'")
    print("\nType 'quit' to exit.\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit']:
                break
            
            if not user_input:
                continue
            
            print("\n🤔 Processing...\n")
            result = await agent.run(user_input)
            print(f"\n🤖 {result.get('output', 'No output')}\n")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
    
    print("\n👋 Goodbye!")


if __name__ == "__main__":
    asyncio.run(main())
