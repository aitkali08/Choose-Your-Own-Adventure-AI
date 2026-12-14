
import time

from sqlalchemy.orm import Session

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from core.config import settings
from core.prompts import STORY_PROMPT
from core.models import StoryLLMResponse, StoryNodeLLM
from models.story import Story, StoryNode

from dotenv import load_dotenv

load_dotenv()


class StoryGenerator:

    @classmethod
    def _get_llm(cls):
        return ChatGoogleGenerativeAI(
            model="gemini-3.8-flash",
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.7
        )

    @classmethod
    def generate_story(cls, db: Session, session_id: str, theme: str = "fantasy") -> Story:
        total_start = time.perf_counter()

        llm = cls._get_llm()
        story_parser = PydanticOutputParser(
            pydantic_object=StoryLLMResponse
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", STORY_PROMPT),
            ("human", f"Create the story with this theme: {theme}")
        ]).partial(
            format_instructions=story_parser.get_format_instructions()
        )

        generation_start = time.perf_counter()

        raw_response = llm.invoke(prompt.invoke({}))

        generation_time = time.perf_counter() - generation_start

        print(f"Gemini generation time: {generation_time:.2f} seconds")

        content = raw_response.content

        if isinstance(content, str):
            response_text = content

        elif isinstance(content, list):
            text_parts = []

            for block in content:
                if isinstance(block, str):
                    text_parts.append(block)
                elif isinstance(block, dict) and isinstance(block.get("text"), str):
                    text_parts.append(block["text"])

            response_text = "\n".join(text_parts)

        else:
            raise TypeError(
                f"Unexpected response content type: {type(content)}"
            )

        parsing_start = time.perf_counter()

        story_structure = story_parser.parse(response_text)

        parsing_time = time.perf_counter() - parsing_start

        print(f"Parsing time: {parsing_time:.2f} seconds")

        story_db = Story(
            title=story_structure.title,
            session_id=session_id
        )

        db.add(story_db)
        db.flush()

        root_node_data = story_structure.rootNode

        if isinstance(root_node_data, dict):
            root_node_data = StoryNodeLLM.model_validate(root_node_data)

        processing_start = time.perf_counter()

        root_node = cls._process_story_node(
            db,
            story_db.id,
            root_node_data,
            is_root=True
        )

        processing_time = time.perf_counter() - processing_start

        node_count = db.query(StoryNode).filter(
            StoryNode.story_id == story_db.id
        ).count()

        print(f"Tree processing time: {processing_time:.2f} seconds")
        print(f"Generated nodes: {node_count}")

        commit_start = time.perf_counter()

        db.commit()

        commit_time = time.perf_counter() - commit_start
        total_time = time.perf_counter() - total_start

        print(f"Database commit time: {commit_time:.2f} seconds")
        print(f"Total story generation time: {total_time:.2f} seconds")

        return story_db

    @classmethod
    def _process_story_node(
        cls,
        db: Session,
        story_id: int,
        node_data: StoryNodeLLM,
        is_root: bool = False
    ) -> StoryNode:

        node = StoryNode(
            story_id=story_id,
            content=node_data.content,
            is_root=is_root,
            is_ending=node_data.isEnding,
            is_winning_ending=node_data.isWinningEnding,
            options=[]
        )

        db.add(node)
        db.flush()

        if not node.is_ending and node_data.options:
            options_list = []

            for option_data in node_data.options:
                next_node = option_data.nextNode

                if isinstance(next_node, dict):
                    next_node = StoryNodeLLM.model_validate(next_node)

                child_node = cls._process_story_node(
                    db,
                    story_id,
                    next_node
                )

                options_list.append({
                    "text": option_data.text,
                    "node_id": child_node.id
                })

            node.options = options_list

        db.flush()

        return node
