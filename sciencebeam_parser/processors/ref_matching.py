import logging
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import List, Mapping, Optional, Sequence, Set, Tuple

from sciencebeam_parser.utils.tokenizer import iter_tokenized_tokens


LOGGER = logging.getLogger(__name__)


class ContentIdMatcher(ABC):
    @abstractmethod
    def get_id_by_text(self, text: str) -> Optional[str]:
        pass


def get_normalized_key_text(text: str):
    return re.sub(
        r'[^a-z0-9]',
        '',
        text.lower()
    )


def get_token_prefix_normalized_key_text(text: str, prefix_length: int = 1):
    return ''.join([
        get_normalized_key_text(
            token if re.search(r'\d', token) else token[:prefix_length]
        )
        for token in re.split(r'\s', text)
    ])


def get_normalized_key_tokens(text: str):
    return [
        get_normalized_key_text(token)
        for token in iter_tokenized_tokens(text)
        if token.strip()
    ]


YEAR_PATTERN = r'(?<!\d)(?:1[5-9]\d\d|20\d\d)(?!\d)'


def get_years(text: str) -> List[str]:
    return re.findall(YEAR_PATTERN, text)


def get_capitalised_words(text: str) -> List[str]:
    return [
        token
        for token in iter_tokenized_tokens(text)
        if len(token) >= 2 and token[0].isupper() and token[0].isalpha()
    ]


class SimpleContentIdMatcher(ContentIdMatcher):
    def __init__(self, text_by_content_id: Mapping[str, str], prefix_length: int = 1):
        self.text_by_content_id = text_by_content_id
        self.content_id_by_text = {
            get_normalized_key_text(value): key
            for key, value in text_by_content_id.items()
        }
        self.content_id_by_token_prefix_text = {
            get_token_prefix_normalized_key_text(value, prefix_length=prefix_length): key
            for key, value in text_by_content_id.items()
        }
        self.prefix_length = prefix_length

    def get_id_by_text(self, text: str) -> Optional[str]:
        content_id = self.content_id_by_text.get(get_normalized_key_text(text))
        if content_id:
            return content_id
        content_id = self.content_id_by_token_prefix_text.get(
            get_token_prefix_normalized_key_text(text, prefix_length=self.prefix_length)
        )
        return content_id


class PartialContentIdMatcher(ContentIdMatcher):
    """The reference holding most of the text's words. A text giving a year links only
    to a reference holding that year, ranked by the capitalised words they share."""

    def __init__(self, text_by_content_id: Mapping[str, str]):
        self.key_tokens_by_content_id = {
            content_id: set(get_normalized_key_tokens(text)) - {''}
            for content_id, text in text_by_content_id.items()
        }
        self.years_by_content_id = {
            content_id: set(get_years(text))
            for content_id, text in text_by_content_id.items()
        }

    def _candidates_and_words(self, text: str) -> Tuple[List[str], Set[str]]:
        years = set(get_years(text))
        if not years:
            return list(self.key_tokens_by_content_id), set(get_normalized_key_tokens(text))
        return (
            [
                content_id
                for content_id, reference_years in self.years_by_content_id.items()
                if years <= reference_years
            ],
            {get_normalized_key_text(word) for word in get_capitalised_words(text)}
        )

    def get_id_by_text(self, text: str) -> Optional[str]:
        candidates, words = self._candidates_and_words(text)
        words.discard('')
        content_id_counts = Counter({
            content_id: len(words & self.key_tokens_by_content_id[content_id])
            for content_id in candidates
        })
        LOGGER.debug('content_id_counts: %s (text: %r)', content_id_counts, text)
        ranked = [
            (content_id, count)
            for content_id, count in content_id_counts.most_common(2)
            if count
        ]
        if not ranked or (len(ranked) == 2 and ranked[0][1] == ranked[1][1]):
            return None
        return ranked[0][0]


class ChainedContentIdMatcher(ContentIdMatcher):
    def __init__(self, content_id_matchers: Sequence[ContentIdMatcher]):
        self.content_id_matchers = content_id_matchers

    def get_id_by_text(self, text: str) -> Optional[str]:
        for content_id_matcher in self.content_id_matchers:
            content_id = content_id_matcher.get_id_by_text(text)
            if content_id:
                return content_id
        return None
