import logging
import os
import re
import shutil
import stat
from typing import List, Optional, Sequence

import pdfalto

from sciencebeam_parser.utils.background_process import exec_with_logging


LOGGER = logging.getLogger(__name__)


PDFALTO_VERSION = f'v{pdfalto.__version__}'

# A document that takes longer than this is not one the service can serve.
DEFAULT_PDFALTO_TIMEOUT_SECONDS = 120.0

# What Grobid allows the same binary over the same documents.
DEFAULT_PDFALTO_MEMORY_LIMIT_MB = 6096

# Bitmap images pdfalto may extract from one document, Grobid's value for the
# same binary. The per-page SVGs it writes for vector graphics are separate.
DEFAULT_PDFALTO_FILES_LIMIT = 2000

# Vector paths pdfalto may emit for one page.
DEFAULT_PDFALTO_VECTOR_LIMIT = 20000

PRLIMIT_BINARY_NAME = 'prlimit'

# pdfalto writes one of these a page for vector graphics; `-filesLimit` leaves them be.
SVG_SUFFIX = '.svg'


def get_default_pdfalto_binary_path() -> str:
    """Path of the pdfalto executable shipped by the ``pdfalto`` wheel.

    The wheel is platform specific (linux/mac, x86_64/arm64), so this replaces
    the per-platform GitHub release download. The ``pdfalto`` package honours
    ``PDFALTO_BINARY`` for pointing at a locally built executable instead.
    """
    return str(pdfalto.binary_path())


def get_prlimit_path() -> Optional[str]:
    """Path of `prlimit`, on a platform that has it."""
    return shutil.which(PRLIMIT_BINARY_NAME)


def get_memory_limited_command(
    command: Sequence[str],
    memory_limit_mb: Optional[int],
    prlimit_path: Optional[str]
) -> List[str]:
    """Return the command run under a limit on the address space it may map."""
    if not memory_limit_mb or not prlimit_path:
        return list(command)
    # Setting the limit in a `preexec_fn` would run after fork in a service that
    # is threaded, which Python does not support.
    return [
        prlimit_path,
        '--as=%d' % (memory_limit_mb * 1024 * 1024),
        '--'
    ] + list(command)


def get_annotation_xml_path(alto_xml_path: str) -> str:
    """Return the path pdfalto writes the PDF's annotations to, beside the ALTO XML."""
    return re.sub(r'\.xml$', '', alto_xml_path) + '_annot.xml'


def get_asset_directory_path(alto_xml_path: str) -> str:
    """Return the directory pdfalto writes a document's graphics to."""
    return alto_xml_path + '_data'


def get_extracted_image_count(asset_directory_path: str) -> int:
    """How many bitmap images pdfalto extracted, which `-filesLimit` is the ceiling on."""
    if not os.path.isdir(asset_directory_path):
        return 0
    return sum(
        1 for filename in os.listdir(asset_directory_path)
        if not filename.endswith(SVG_SUFFIX)
    )


class PdfAltoWrapper:
    def __init__(
        self,
        binary_path: str,
        timeout_seconds: Optional[float] = DEFAULT_PDFALTO_TIMEOUT_SECONDS,
        memory_limit_mb: Optional[int] = DEFAULT_PDFALTO_MEMORY_LIMIT_MB,
        files_limit: Optional[int] = DEFAULT_PDFALTO_FILES_LIMIT,
        vector_limit: Optional[int] = DEFAULT_PDFALTO_VECTOR_LIMIT
    ):
        self.binary_path = binary_path
        self.timeout_seconds = timeout_seconds
        self.memory_limit_mb = memory_limit_mb
        self.files_limit = files_limit
        self.vector_limit = vector_limit
        self.prlimit_path = get_prlimit_path()
        if memory_limit_mb and not self.prlimit_path:
            LOGGER.warning(
                'no %r: pdfalto will run without a memory limit', PRLIMIT_BINARY_NAME
            )

    def ensure_executable(self):
        if os.access(self.binary_path, os.X_OK):
            return
        st = os.stat(self.binary_path)
        os.chmod(self.binary_path, st.st_mode | stat.S_IEXEC)

    def get_command(
        self,
        pdf_path: str,
        output_path: str,
        first_page: Optional[int] = None,
        last_page: Optional[int] = None
    ):
        command = [
            self.binary_path,
            '-noImageInline',
            '-fullFontName',
            '-noLineNumbers',
            '-discardClippedText',
            '-annotation'
        ]
        if self.files_limit:
            command.extend(['-filesLimit', str(self.files_limit)])
        if self.vector_limit:
            command.extend(['-vectorLimit', str(self.vector_limit)])
        if first_page:
            command.extend(['-f', str(first_page)])
        if last_page:
            command.extend(['-l', str(last_page)])
        command.extend([
            pdf_path,
            output_path
        ])
        return get_memory_limited_command(
            command, self.memory_limit_mb, self.prlimit_path
        )

    def convert_pdf_to_pdfalto_xml(
        self,
        pdf_path: str,
        output_path: str,
        first_page: Optional[int] = None,
        last_page: Optional[int] = None
    ):
        command = self.get_command(
            pdf_path, output_path, first_page=first_page, last_page=last_page
        )
        LOGGER.info('command: %s', command)
        LOGGER.info('command str: %s', ' '.join(command))
        with exec_with_logging(
            command, logging_prefix='pdfalto', process_timeout=self.timeout_seconds
        ) as _:
            pass
        self.log_where_the_files_limit_was_reached(output_path)

    def log_where_the_files_limit_was_reached(self, output_path: str):
        """pdfalto says nothing when `-filesLimit` stops it writing a document's images."""
        if not self.files_limit:
            return
        image_count = get_extracted_image_count(get_asset_directory_path(output_path))
        if image_count >= self.files_limit:
            LOGGER.warning(
                'extracted %d images, the files_limit ceiling: the document may carry'
                ' figures that were left out',
                image_count
            )
