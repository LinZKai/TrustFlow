class ApplicationNotFoundError(LookupError):
    """找不到指定案件或其工作流程 checkpoint。"""


class ApplicationActionConflictError(RuntimeError):
    """要求的操作與案件目前狀態不相容。"""
