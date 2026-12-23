from triage import data_gen
from triage.data_gen import CATEGORIES, N_HISTORY_PER_CATEGORY, N_TEST_PER_CATEGORY, SERVICES


def test_same_seed_gives_identical_data():
    assert data_gen.generate(7) == data_gen.generate(7)


def test_different_seed_gives_different_data():
    assert data_gen.generate(7)["history"] != data_gen.generate(8)["history"]


def test_sizes_and_ids(kb):
    assert len(kb.history) == len(CATEGORIES) * N_HISTORY_PER_CATEGORY
    assert len(kb.test) == len(CATEGORIES) * N_TEST_PER_CATEGORY
    assert len({i["id"] for i in kb.history}) == len(kb.history)
    assert len({i["id"] for i in kb.test}) == len(kb.test)


def test_labels_are_kept_apart_from_the_text_a_model_sees(kb):
    for incident in kb.test:
        assert set(incident["labels"]) == {"root_cause", "owner_team", "tsg_id", "duplicate_of"}
        assert "root_cause" not in incident and "owner_team" not in incident


def test_every_recurrence_points_at_a_real_past_incident_with_the_same_cause(kb):
    recurrences = [i for i in kb.test if i["labels"]["duplicate_of"]]
    assert recurrences, "the dataset should contain recurrences"
    for incident in recurrences:
        original = kb.past_incident(incident["labels"]["duplicate_of"])
        assert original["root_cause"] == incident["labels"]["root_cause"]
        assert original["service"] == incident["service"]


def test_every_cause_has_a_guide_and_valid_owner(kb):
    guides = {g["root_cause"] for g in kb.tsgs}
    teams = set(SERVICES.values()) | {c.owner for c in CATEGORIES}
    for category in CATEGORIES:
        assert category.key in guides
        assert len(category.concepts) == 3 and all(len(group) == 4 for group in category.concepts)
    assert all(i["owner_team"] in teams for i in kb.history)


def test_both_splits_are_populated(kb):
    splits = [i["split"] for i in kb.test]
    assert splits.count("dev") == splits.count("eval") == len(kb.test) // 2
