"""LangChain LCEL chain compositions for outline and section generation."""
from __future__ import annotations

from typing import Any

from llm.prompts import OUTLINE_PROMPT, SECTION_PROMPT, SYSTEM_RULES
from llm.schemas import ReportOutline, ReportSection


def get_outline_parser() -> Any:
    """Return PydanticOutputParser for ReportOutline."""
    from langchain_core.output_parsers import PydanticOutputParser

    return PydanticOutputParser(pydantic_object=ReportOutline)


def get_section_parser() -> Any:
    """Return PydanticOutputParser for ReportSection."""
    from langchain_core.output_parsers import PydanticOutputParser

    return PydanticOutputParser(pydantic_object=ReportSection)


def create_outline_chain(llm: Any, prompt_template: str = OUTLINE_PROMPT) -> Any:
    """Build LCEL prompt | model | parser chain for Stage 1 outline generation."""
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_RULES),
            ("human", prompt_template),
        ]
    )
    parser = get_outline_parser()
    return prompt | llm | parser


def create_section_chain(llm: Any, prompt_template: str = SECTION_PROMPT) -> Any:
    """Build LCEL prompt | model | parser chain for Stage 2 section generation."""
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_RULES),
            ("human", prompt_template),
        ]
    )
    parser = get_section_parser()
    return prompt | llm | parser
