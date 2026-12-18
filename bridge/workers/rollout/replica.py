from verl.workers.rollout.replica import TokenOutput
from typing import Optional, Union


class VerlToolTokenOutput(TokenOutput):
    finish_reason: Optional[str] = None
    stop_reason: Optional[Union[str, int]] = None
    text: Optional[str] = None
    finished: Optional[bool] = None
