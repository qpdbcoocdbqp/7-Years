"""One request, returned as a plain record."""
import json
import time

import openai

ATTEMPTS = 5
RETRY = (openai.InternalServerError, openai.APIConnectionError, openai.RateLimitError)


def refusal(e) -> bool:
    """True if the server rejected this request's schema. That is a result; any other error is raised."""
    if isinstance(e, openai.InternalServerError):   # llama.cpp answers 500 for a schema it cannot convert
        return any(word in str(e).lower() for word in ("schema", "grammar"))
    return isinstance(e, (openai.BadRequestError, openai.UnprocessableEntityError))


class Client:
    def __init__(self, api: openai.OpenAI, model: str, attempts=ATTEMPTS):
        self.completions, self.model, self.attempts = api.chat.completions, model, attempts

    def warm_up(self):
        """Load the model, so that loading is not timed; also fails early on a wrong URL, key or model id."""
        self._send(self.completions.create, messages=[{"role": "user", "content": "hi"}], max_tokens=5)

    def create(self, messages, response_format, params, extra=None):
        """response_format as a raw dict through create(). extra: additional request-body fields."""
        return self._record(self.completions.with_raw_response.create, messages, response_format, params, extra)

    def parse(self, messages, response_format, params, extra=None):
        """response_format as a Pydantic class or dict through parse()."""
        return self._record(self.completions.with_raw_response.parse, messages, response_format, params, extra)

    def _send(self, method, **kw):
        """(response, seconds of the attempt that succeeded)"""
        for attempt in range(1, self.attempts + 1):
            start = time.time()
            try:
                return method(model=self.model, **kw), time.time() - start
            except RETRY as e:
                if attempt == self.attempts or refusal(e):
                    raise
                time.sleep(3 * attempt)

    def _record(self, method, messages, response_format, params, extra):
        try:
            raw, sec = self._send(method, messages=messages, response_format=response_format, extra_body=extra or None, **params)
        except openai.APIStatusError as e:
            if not refusal(e):
                raise
            return {"error": str(e)[:600], "status": e.status_code}
        body = json.loads(raw.text)
        choice, usage = body["choices"][0], body.get("usage") or {}
        message, parse_error = choice["message"], None
        try:
            raw.parse()
        except Exception as e:   # LengthFinishReasonError, pydantic.ValidationError, ...: what a caller of parse() gets
            parse_error = f"{type(e).__name__}: {e}"[:300]
        return {"content": message.get("content"), "finish": choice.get("finish_reason"), "parse_error": parse_error,
                "reasoning": len(message.get("reasoning_content") or message.get("reasoning") or ""),
                "ptok": usage.get("prompt_tokens"), "ctok": usage.get("completion_tokens"), "sec": sec}
