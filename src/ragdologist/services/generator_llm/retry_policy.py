import logging

import httpx
from google.genai.errors import ServerError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ragdologist.core.exceptions import RemoteFailureError, ServiceOverloadError

logger = logging.getLogger(__name__)

# auto retry using tenacity :
# on Free Tier (and maybe even on higher tiers, I don't know)
# I used to get a LOT of 503 because of high demand,
# so I implemented an automatic retry policy that is 
# shared across the whole project
global_retry_policy = retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=30, max=120),
    retry=retry_if_exception_type((
        ServiceOverloadError, RemoteFailureError, 
        ServerError,
        httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadTimeout
    )),
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
            