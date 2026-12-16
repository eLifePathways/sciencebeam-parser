import logging
import re
import unicodedata
from abc import ABC, abstractmethod
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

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


def get_normalized_word(text: str) -> str:
    """The word in lower case without accents or punctuation, in any script."""
    decomposed = unicodedata.normalize('NFKD', text.lower())
    return re.sub(r'[\W_]', '', ''.join(c for c in decomposed if not unicodedata.combining(c)))


def get_normalized_words(text: str) -> List[str]:
    return [get_normalized_word(token) for token in iter_tokenized_tokens(text)]


YEAR_PATTERN = r'(?<!\d)(?:1[5-9]\d\d|20\d\d)(?!\d)'


def get_years(text: str) -> List[str]:
    return re.findall(YEAR_PATTERN, text)


def _is_caseless_letter(character: str) -> bool:
    return character.isalpha() and not character.isupper() and not character.islower()


def get_capitalised_words(text: str) -> List[str]:
    return [
        token
        for token in iter_tokenized_tokens(text)
        if (len(token) >= 2 and token[0].isupper()) or _is_caseless_letter(token[0])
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


def _first_key_word(text: str) -> str:
    words = get_capitalised_words(text)
    return get_normalized_word(words[0]) if words else ''


class PartialContentIdMatcher(ContentIdMatcher):
    """The reference sharing most of the text's capitalised words, linking nothing on a
    tie or without one.

    A text giving a year links only to a reference holding that year. A tie goes to the
    reference holding the year with its letter (`2010a`), then to the one holding the
    names before its first year, where its authors are, then to the one led by the first
    name that any candidate's authors hold."""

    def __init__(self, text_by_content_id: Mapping[str, str]):
        self.key_tokens_by_content_id = {
            content_id: set(get_normalized_words(text)) - {''}
            for content_id, text in text_by_content_id.items()
        }
        self.years_by_content_id = {
            content_id: set(get_years(text))
            for content_id, text in text_by_content_id.items()
        }
        self.author_tokens_by_content_id = {
            content_id: set(get_normalized_words(re.split(YEAR_PATTERN, text)[0]))
            for content_id, text in text_by_content_id.items()
        }
        self.first_word_by_content_id = {
            content_id: _first_key_word(text)
            for content_id, text in text_by_content_id.items()
        }

    def _get_rank_by_content_id(self, text: str) -> Dict[str, Tuple[int, ...]]:
        years = set(get_years(text))
        names = {get_normalized_word(word) for word in get_capitalised_words(text)} - {''}
        year_tokens = {
            get_normalized_word(token)
            for token in iter_tokenized_tokens(text)
            if re.match(YEAR_PATTERN + r'[a-z]$', token)
        }
        candidate_ids = [
            content_id
            for content_id, reference_years in self.years_by_content_id.items()
            if years <= reference_years
        ]
        first_word = next((
            name
            for name in map(get_normalized_word, get_capitalised_words(text))
            if any(name in self.author_tokens_by_content_id[c] for c in candidate_ids)
        ), '')
        return {
            content_id: (
                len(names & self.key_tokens_by_content_id[content_id]),
                len(year_tokens & self.key_tokens_by_content_id[content_id]),
                len(names & self.author_tokens_by_content_id[content_id]),
                int(bool(first_word) and first_word == self.first_word_by_content_id[content_id])
            )
            for content_id in candidate_ids
        }

    def get_id_by_text(self, text: str) -> Optional[str]:
        rank_by_content_id = {
            content_id: rank
            for content_id, rank in self._get_rank_by_content_id(text).items()
            if rank[0]
        }
        LOGGER.debug('rank_by_content_id: %s (text: %r)', rank_by_content_id, text)
        ranked = sorted(rank_by_content_id.items(), key=lambda item: item[1], reverse=True)
        if not ranked or (len(ranked) >= 2 and ranked[0][1] == ranked[1][1]):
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
