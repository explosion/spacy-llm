from typing import Iterable, List

from spacy.tokens import Doc
from wasabi import msg

from ...compat import ValidationError
from .task import RELTask
from .util import RelationItem


def parse_responses_v1(
    task: RELTask, shards: Iterable[Iterable[Doc]], responses: Iterable[Iterable[str]]
) -> Iterable[Iterable[List[RelationItem]]]:
    """Parses LLM responses for spacy.REL.v1.
    task (RELTask): Task instance.
    docs (Iterable[Iterable[Doc]]): Doc shards.
    responses (Iterable[Iterable[str]]): LLM responses.
    RETURNS (Iterable[Iterable[List[RelationItem]]]): List of RelationItem instances per shard/response.
    """
    for responses_for_doc, shards_for_doc in zip(responses, shards):
        results_for_doc: List[List[RelationItem]] = []
        for response, shard in zip(responses_for_doc, shards_for_doc):
            # Prompts use document-wide ENT ids. Return indices into this shard's entities.
            entity_indices = {
                ent.id_ if ent.id_.startswith("ENT") else f"ENT{i}": i
                for i, ent in enumerate(shard.ents)
            }
            relations: List[RelationItem] = []
            for line in response.strip().split("\n"):
                try:
                    rel_item = RelationItem.model_validate_json(line)
                    dep = entity_indices.get(f"ENT{rel_item.dep}")
                    dest = entity_indices.get(f"ENT{rel_item.dest}")
                    if dep is not None and dest is not None:
                        rel_item.dep = dep
                        rel_item.dest = dest
                        relations.append(rel_item)
                except ValidationError:
                    msg.warn(
                        "Validation issue",
                        line,
                        show=task.verbose,
                    )

            results_for_doc.append(relations)

        yield results_for_doc
