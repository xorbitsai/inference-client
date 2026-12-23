import pytest

from xinference_client.types import CreateCompletionTorch


def test_request_priority_validation():
    assert CreateCompletionTorch().priority == 0
    assert CreateCompletionTorch(priority=-1).priority == -1
    with pytest.raises(ValueError, match="priority"):
        CreateCompletionTorch(priority=True)
