"""Shared local tool & knowledge library for FinSec Pi-Agent extensions."""
from .knowledge_base import FINANCE_HANDBOOK, query_knowledge
from .finance_tools import analyze_table, safe_finance_eval


def __getattr__(name):
    if name in {'ROLE_TOOL_NAMES', 'ReActWorkspace', 'TOOL_SCHEMA_MAP', 'TOOL_SCHEMAS', 'ToolExecutor'}:
        from . import tools
        return getattr(tools, name)
    raise AttributeError(name)


__all__ = [
    'FINANCE_HANDBOOK',
    'ROLE_TOOL_NAMES',
    'ReActWorkspace',
    'TOOL_SCHEMAS',
    'TOOL_SCHEMA_MAP',
    'ToolExecutor',
    'analyze_table',
    'query_knowledge',
    'safe_finance_eval',
]
