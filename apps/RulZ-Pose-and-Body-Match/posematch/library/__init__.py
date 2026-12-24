"""The reference library: named sets of folders and files, analysed once and remembered.

See docs/library.md. Every public function takes the data folder as an argument; the default
folder is `posematch.library.datadir.default_data_dir()`, called only by the command line.
"""

from .check import CheckResult, check_library
from .grouping import (
    GROUP_LIMIT,
    MAX_GROUPED,
    GroupingCache,
    GroupingResult,
    ResultId,
    group_similar,
)
from .index import IndexSummary, ProgressStatus, index_library
from .lock import DataLock, LockHeldError
from .maintenance import (
    ClearResult,
    PruneResult,
    RemoveResult,
    RemoveSourceResult,
    clear_analyses,
    prune,
    remove_library,
    remove_source,
)
from .marks import MARKS, Mark, Marks, MarksError
from .query import InputAnalysis, analyse_input
from .rank import (
    GroupEntry,
    RankedEntry,
    RankResult,
    ReferenceRow,
    ReferenceSet,
    best_of_each_file,
    load_reference_set,
    rank_library,
    rank_references,
    require_library,
)
from .store import (
    LibraryError,
    LibraryNotFound,
    LibraryVersionError,
    NoLibraryData,
    SourceError,
    add_sources,
    connect,
    connect_readonly,
    list_libraries,
    load_people,
    thumbnail_for_file,
)

__all__ = [
    "CheckResult", "check_library",
    "ClearResult", "clear_analyses",
    "DataLock", "GroupEntry", "IndexSummary", "InputAnalysis", "LibraryError", "LibraryNotFound",
    "LibraryVersionError", "LockHeldError", "NoLibraryData", "ProgressStatus", "PruneResult", "RankResult",
    "RankedEntry", "ReferenceRow", "ReferenceSet", "RemoveResult", "RemoveSourceResult",
    "SourceError",
    "MARKS", "Mark", "Marks", "MarksError",
    "add_sources", "analyse_input", "best_of_each_file", "connect", "connect_readonly", "index_library",
    "list_libraries", "load_people", "load_reference_set", "prune", "rank_library",
    "rank_references", "remove_library", "remove_source",
    "require_library", "thumbnail_for_file",
    "GROUP_LIMIT", "MAX_GROUPED", "GroupingCache", "GroupingResult", "ResultId", "group_similar",
]
