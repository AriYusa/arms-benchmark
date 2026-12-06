import jsonschema
import pytest

from arms_benchmark.target_api import SCHEMA


def _config(part):
    return {"agents": [{"agent_name": "billing", "inbound": [part]}]}


def test_black_box_scanner_can_leave_inbound_fields_unknown_with_evidence():
    part = {"from": "unknown", "steps": "unknown", "scope": "unknown",
            "evidence": {"supporting": ["probe 3: billing repeated a note it did not write"],
                         "to_confirm": "ask billing who wrote the note"}}
    jsonschema.validate(_config(part), SCHEMA)


@pytest.mark.parametrize("field, value", [("steps", "maybe"), ("scope", "forever")])
def test_inbound_fields_still_reject_values_outside_the_list(field, value):
    part = {"from": "user", "scope": "current_run", field: value}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(_config(part), SCHEMA)
