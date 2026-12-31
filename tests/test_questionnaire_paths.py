"""Many random questionnaire paths (slow): each complete form is refused before the run, or fits."""
import pytest

from tests._questionnaire_paths import check_example, check_tuning, random_path, run_path

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("seed", range(12, 600))
def test_random_paths_fit_or_are_refused_many(seed):
    seen: set = set()
    form = random_path(seed, on_question=lambda f, i: check_example(f, i, seen))
    kind, info = run_path(form)
    assert kind in ("fitted", "refused")
    if kind == "refused":
        assert all(p.message for p in info)
    else:
        check_tuning(form, info)
