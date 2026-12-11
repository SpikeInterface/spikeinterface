import os

from spikeinterface.core import BinaryRecordingExtractor
from spikeinterface.core.core_tools import define_function_handling_dict_from_class
from .basepreprocessor import BasePreprocessor, BasePreprocessorSegment


class DropPageCacheRecording(BasePreprocessor):
    """
    Drops the pages of a binary recording's files from the OS page cache after every read.

    The OS keeps the data read from a file in memory (the page cache) in case it is read again.
    Under a container memory limit, repeated passes over a large file can fill that limit and stall
    the program while the kernel evicts pages. This preprocessor asks the kernel to evict the file's
    pages after every call to `get_traces`, so only the data being processed stays in memory.

    It must be applied directly on the binary recording, before any other preprocessing step, so every
    read further up the chain goes through it. It only works on Linux, as it uses `os.posix_fadvise`.

    Parameters
    ----------
    recording : BinaryRecordingExtractor
        The binary recording whose pages are dropped.
    """

    def __init__(self, recording):
        assert hasattr(os, "posix_fadvise"), "drop_page_cache needs os.posix_fadvise, which is only available on Linux"
        assert isinstance(recording, BinaryRecordingExtractor), (
            "drop_page_cache must be applied directly on a BinaryRecordingExtractor"
        )

        BasePreprocessor.__init__(self, recording)
        for parent_segment in recording.segments:
            self.add_recording_segment(DropPageCacheRecordingSegment(parent_segment, parent_segment.file_path))

        self._kwargs = dict(recording=recording)

    # This is still a binary-compatible recording and it should behave as such
    def is_binary_compatible(self) -> bool:
        return True

    def get_binary_description(self):
        return self._kwargs["recording"].get_binary_description()


class DropPageCacheRecordingSegment(BasePreprocessorSegment):
    def __init__(self, parent_recording_segment, file_path):
        BasePreprocessorSegment.__init__(self, parent_recording_segment)
        self.file_path = file_path

    def get_traces(self, start_frame, end_frame, channel_indices):
        traces = self.parent_recording_segment.get_traces(start_frame, end_frame, channel_indices)
        fd = os.open(self.file_path, os.O_RDONLY)
        # Offset 0 and length 0 drop the whole file. Every read drops it, so only the last chunk or two
        # are cached, and this frees the same pages as dropping the chunk's byte range.
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
        return traces


# function for API
drop_page_cache = define_function_handling_dict_from_class(source_class=DropPageCacheRecording, name="drop_page_cache")
