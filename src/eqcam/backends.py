"""Vision-language backends: each reviews one image (the 2 x 2 tile of a camera) with its text, and returns the
findings as a dict following eqcam.schema.FINDINGS_SCHEMA

  claude   Claude through the Anthropic API, or through Google Vertex AI (platform="vertex")
  gemini   Gemini through Google Vertex AI
  qwen     Qwen3-VL, Qwen3.5+ (or another open model) behind an OpenAI-compatible server, e.g., vLLM;
           thinking off or at a reasoning effort; optionally the people boxed again on each full frame

The SDKs are imported only by the backend that needs them (pip install "eqcam[claude]", "eqcam[gemini]").
"""

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .schema import FINDINGS_SCHEMA, SYSTEM_PROMPT, validate


@dataclass
class Result:
    findings: dict | None
    model: str
    usage: dict = field(default_factory=dict)
    error: str | None = None
    raw: str = ''


PEOPLE_PROMPT = ('Locate every person in the image, including small, distant and partly hidden people. Output a JSON '
                 'list: [{"bbox_2d": [x1, y1, x2, y2], "label": "person"}, ...], or [] if there are none.')
BBOX_2D = re.compile(r'"bbox_2d"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]')


def parse_bbox_2d(text):
    """The boxes (x0, y0, x1, y1), 0-1000 of the image, in Qwen's grounding answer; also those of an answer cut
    off midway; clipped to the image, empty ones skipped"""
    boxes = []
    for m in BBOX_2D.finditer(re.sub(r'<think>.*?</think>', '', text, flags=re.S)):
        try:
            x0, y0, x1, y1 = (min(1000.0, max(0.0, float(v))) for v in m.groups())
        except ValueError:
            continue
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        if x1 > x0 and y1 > y0:
            boxes.append((x0, y0, x1, y1))
    return boxes


def drop_loops(boxes, run=6, tol=3.0):
    """The boxes without the runs of at least run consecutive ones of the same size stepping by the same offset
    (within tol, 0-1000): a model looping on a pattern (a row of boxes along a line or the same box over and
    over), not people; and the number dropped"""
    def same(a, b):
        return all(abs(u - v) <= tol for u, v in zip(a, b))

    keep, k, dropped = [], 0, 0
    while k < len(boxes):
        j = k + 1
        size = lambda b: (b[2] - b[0], b[3] - b[1])               # noqa: E731
        step = lambda a, b: (b[0] - a[0], b[1] - a[1])            # noqa: E731
        while j < len(boxes) and same(size(boxes[j]), size(boxes[k])) and \
                (j == k + 1 or same(step(boxes[j - 1], boxes[j]), step(boxes[k], boxes[k + 1]))):
            j += 1
        if j - k >= run:
            dropped += j - k
        else:
            keep += boxes[k:j]
        k = j
    return keep, dropped


@dataclass
class People:
    """The people located in one image: boxes (x0, y0, x1, y1), 0-1000 of the image"""
    boxes: list
    usage: dict = field(default_factory=dict)
    error: str | None = None


def parse_findings(text):
    """The findings from a model's text: the JSON object in it (a model without structured output may wrap it
    in a code fence or add a reasoning block)"""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find('{'), text.rfind('}')
        if start < 0 or end <= start:
            raise
        return json.loads(text[start:end + 1])


def finish(model, text, usage):
    """A Result from a model's text, with the schema problems as the error"""
    try:
        findings = parse_findings(text)
    except json.JSONDecodeError as err:
        return Result(None, model, usage, f'not JSON: {err}', text)
    problems = validate(findings)
    return Result(findings, model, usage, '; '.join(problems) if problems else None, text)


def with_retries(call, tries=4, wait=5.0, retryable=lambda err: False):
    """Call, retrying with exponential backoff on the errors retryable says are transient"""
    for k in range(tries):
        try:
            return call()
        except Exception as err:                       # noqa: BLE001 - classified by retryable
            if k == tries - 1 or not retryable(err):
                raise
            time.sleep(wait * 2 ** k)


# --------------------------------------------------------------------------------------------- Claude

class ClaudeBackend:
    """Claude, with structured output (the findings schema) and adaptive thinking at the given effort; on the
    Anthropic API, refusals of the models that support it fall back server-side to Anthropic's default model"""

    name = 'claude'
    FALLBACK_MODELS = {'claude-opus-5-5', 'claude-opus-5', 'claude-fable-5-1', 'claude-sonnet-5-5'}

    def __init__(self, model='claude-opus-5-5', platform='anthropic', effort='medium', project=None,
                 region='global', max_tokens=16000, max_retries=5, client=None):
        self.model, self.platform, self.effort, self.max_tokens = model, platform, effort, max_tokens
        if client is None:
            import anthropic
            if platform == 'vertex':
                client = anthropic.AnthropicVertex(project_id=project or os.environ.get('GOOGLE_CLOUD_PROJECT'),
                                                   region=region, max_retries=max_retries)
            elif platform == 'anthropic':
                client = anthropic.Anthropic(max_retries=max_retries)     # credentials from the environment
            else:
                raise ValueError(f'unknown platform {platform!r}: anthropic or vertex')
        self.client = client

    def request(self, image, text):
        """The arguments of the Messages API call"""
        kwargs = dict(
            model=self.model, max_tokens=self.max_tokens,
            system=[{'type': 'text', 'text': SYSTEM_PROMPT, 'cache_control': {'type': 'ephemeral'}}],
            messages=[{'role': 'user', 'content': [
                {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg',
                                             'data': base64.standard_b64encode(image).decode()}},
                {'type': 'text', 'text': text}]}],
            output_config={'effort': self.effort,
                           'format': {'type': 'json_schema', 'schema': FINDINGS_SCHEMA}},
        )
        if self.platform == 'anthropic' and self.model in self.FALLBACK_MODELS:
            kwargs.update(betas=['server-side-fallback-2026-07-01'], fallbacks='default')
        return kwargs

    @staticmethod
    def describe_error(err):
        """A short description of an API error (the SDK has already retried the transient ones), or None if
        err is not one"""
        import anthropic
        if isinstance(err, anthropic.BadRequestError):         # the request itself is wrong
            return f'bad request: {err.message}'
        if isinstance(err, anthropic.RateLimitError):          # still limited after the SDK's retries
            return f'rate limited: {err.message}'
        if isinstance(err, anthropic.APIStatusError):
            return f'API error {err.status_code}: {err.message}'
        if isinstance(err, anthropic.APIConnectionError):
            return f'connection error: {err}'
        return None

    def review(self, image, text):
        kwargs = self.request(image, text)
        try:
            if 'betas' in kwargs:
                response = self.client.beta.messages.create(**kwargs)
            else:
                response = self.client.messages.create(**kwargs)
        except Exception as err:                              # noqa: BLE001 - API errors recorded, others raised
            message = self.describe_error(err)
            if message is None:
                raise
            return Result(None, self.model, error=message)
        usage = dict(input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens)
        model = getattr(response, 'model', self.model)
        if response.stop_reason == 'refusal':
            details = getattr(response, 'stop_details', None)
            return Result(None, model, usage, f'refusal: {getattr(details, "category", None)}')
        if response.stop_reason == 'max_tokens':
            return Result(None, model, usage, 'stopped at max_tokens')
        text = next((b.text for b in response.content if b.type == 'text'), '')
        return finish(model, text, usage)


# --------------------------------------------------------------------------------------------- Gemini

def gemini_schema(schema):
    """The schema without the keywords Gemini's OpenAPI-style response_schema does not take"""
    if isinstance(schema, dict):
        return {k: gemini_schema(v) for k, v in schema.items() if k != 'additionalProperties'}
    if isinstance(schema, list):
        return [gemini_schema(v) for v in schema]
    return schema


class GeminiBackend:
    """Gemini on Google Vertex AI (google-genai SDK), with JSON output constrained by the findings schema;
    credentials from Application Default Credentials (gcloud auth application-default login)"""

    name = 'gemini'

    def __init__(self, model='gemini-2.5-flash', project=None, location='global', client=None, tries=4):
        self.model, self.tries = model, tries
        if client is None:
            from google import genai
            client = genai.Client(vertexai=True, project=project or os.environ.get('GOOGLE_CLOUD_PROJECT'),
                                  location=location)
        self.client = client

    def config(self):
        from google.genai import types
        common = dict(system_instruction=SYSTEM_PROMPT, response_mime_type='application/json')
        try:                                                  # full JSON Schema, in recent SDKs
            return types.GenerateContentConfig(**common, response_json_schema=FINDINGS_SCHEMA)
        except (TypeError, ValueError):
            return types.GenerateContentConfig(**common, response_schema=gemini_schema(FINDINGS_SCHEMA))

    def review(self, image, text):
        from google.genai import types

        def call():
            return self.client.models.generate_content(
                model=self.model, contents=[types.Part.from_bytes(data=image, mime_type='image/jpeg'), text],
                config=self.config())

        def retryable(err):
            return getattr(err, 'code', None) in (408, 429, 500, 502, 503, 504)
        try:
            response = with_retries(call, self.tries, retryable=retryable)
        except Exception as err:                              # noqa: BLE001 - recorded with the camera
            return Result(None, self.model, error=f'{type(err).__name__}: {err}')
        meta = getattr(response, 'usage_metadata', None)
        usage = dict(input_tokens=getattr(meta, 'prompt_token_count', None),
                     output_tokens=getattr(meta, 'candidates_token_count', None),
                     thinking_tokens=getattr(meta, 'thoughts_token_count', None))
        return finish(self.model, response.text or '', usage)


# ----------------------------------------------------------------------------------------------- Qwen

class QwenBackend:
    """An open vision-language model (default Qwen3-VL) behind an OpenAI-compatible chat completions server,
    such as vLLM (vllm serve Qwen/Qwen3-VL-8B-Instruct); the JSON is constrained by the server's guided
    decoding (response_format json_schema)

    thinking: 'off' (default) asks for the answer directly; 'low', 'medium' or 'xhigh' let a model that reasons
    (Qwen3.5 and later; served with --reasoning-parser qwen3) think first at that reasoning effort, with Qwen's
    sampling for thinking (temperature 1.0, top_p 0.95, top_k 20) instead of greedy decoding. The reasoning counts
    toward max_tokens: by default 2048 without thinking and 16384 with it, and the timeout 300 s and 900 s.
    A sampled answer can loop until max_tokens; with thinking, such a cut-off answer is asked again up to
    cutoff_retries times (greedy decoding without thinking would repeat it).

    people_pass (off by default): Qwen boxes people poorly inside the findings (beside them on the tile, missing
    small ones) but closely in its own grounding format (bbox_2d) on a full frame; with it, eqcam.review asks
    people() on each full frame and uses those boxes for masking. Off because on busy frames the grounding answer
    can loop (a row of boxes) until max_tokens: such loops are dropped and the review's boxes kept for that frame,
    but they cost about a minute each."""

    name = 'qwen'
    THINKING = ('off', 'low', 'medium', 'xhigh')
    people_max_tokens = 2048            # about 80 people a frame; a looping answer stops sooner

    def __init__(self, model='Qwen/Qwen3-VL-8B-Instruct', base_url=None, api_key=None, thinking='off',
                 max_tokens=None, timeout=None, tries=4, cutoff_retries=1, people_pass=False):
        if thinking not in self.THINKING:
            raise ValueError(f'thinking must be one of {", ".join(self.THINKING)}, not {thinking!r}')
        think = thinking != 'off'
        self.model, self.thinking, self.tries, self.people_pass = model, thinking, tries, people_pass
        self.cutoff_retries = cutoff_retries if think else 0
        self.max_tokens = max_tokens or (16384 if think else 2048)
        self.timeout = timeout or (900.0 if think else 300.0)
        self.url = (base_url or os.environ.get('EQCAM_QWEN_URL', 'http://localhost:8000/v1')).rstrip('/')
        self.api_key = api_key or os.environ.get('EQCAM_QWEN_API_KEY')

    def request(self, image, text):
        """The body of the chat completions call"""
        data_url = 'data:image/jpeg;base64,' + base64.standard_b64encode(image).decode()
        if self.thinking == 'off':
            sampling = {'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}
        else:
            sampling = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'reasoning_effort': self.thinking,
                        'chat_template_kwargs': {'enable_thinking': True}}
        return {
            'model': self.model, 'max_tokens': self.max_tokens, **sampling,
            'messages': [{'role': 'system', 'content': SYSTEM_PROMPT},
                         {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': data_url}},
                                                      {'type': 'text', 'text': text}]}],
            'response_format': {'type': 'json_schema',
                                'json_schema': {'name': 'findings', 'schema': FINDINGS_SCHEMA, 'strict': True}},
        }

    def post(self, body):
        """The chat completions answer to body, retrying transient errors"""
        data = json.dumps(body).encode()
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'

        def call():
            req = urllib.request.Request(f'{self.url}/chat/completions', data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.load(resp)

        def retryable(err):
            return (isinstance(err, urllib.error.HTTPError) and err.code in (429, 500, 502, 503, 504)) or \
                isinstance(err, (urllib.error.URLError, TimeoutError)) and not isinstance(err, urllib.error.HTTPError)
        return with_retries(call, self.tries, retryable=retryable)

    def people_request(self, image):
        """The body of the grounding call: Qwen's own format, free text, greedy and without thinking"""
        data_url = 'data:image/jpeg;base64,' + base64.standard_b64encode(image).decode()
        return {'model': self.model, 'max_tokens': self.people_max_tokens, 'temperature': 0,
                'chat_template_kwargs': {'enable_thinking': False},
                'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': data_url}},
                                                          {'type': 'text', 'text': PEOPLE_PROMPT}]}]}

    def people(self, image):
        """The people in one image (a full frame) as People; an answer cut off at max_tokens or looping keeps the
        boxes before the cut and outside the loop and says so in the error (people may be missing)"""
        try:
            out = self.post(self.people_request(image))
        except Exception as err:                              # noqa: BLE001 - recorded with the camera
            return People([], {}, f'{type(err).__name__}: {err}')
        used = out.get('usage') or {}
        usage = dict(input_tokens=used.get('prompt_tokens') or 0, output_tokens=used.get('completion_tokens') or 0)
        choice = out['choices'][0]
        boxes, looped = drop_loops(parse_bbox_2d(choice['message'].get('content') or ''))
        problems = [f'a loop of {looped} repeated boxes dropped'] if looped else []
        if choice.get('finish_reason') == 'length':
            problems.append(f'cut off at max_tokens={self.people_max_tokens}')
        return People(boxes, usage, '; '.join(problems) or None)

    def review(self, image, text):
        body = self.request(image, text)
        usage = dict(input_tokens=0, output_tokens=0)          # summed over the tries
        for attempt in range(1 + self.cutoff_retries):
            try:
                out = self.post(body)
            except Exception as err:                          # noqa: BLE001 - recorded with the camera
                return Result(None, self.model, usage if attempt else {}, f'{type(err).__name__}: {err}')
            used = out.get('usage') or {}
            usage['input_tokens'] += used.get('prompt_tokens') or 0
            usage['output_tokens'] += used.get('completion_tokens') or 0
            choice = out['choices'][0]
            result = finish(out.get('model', self.model), choice['message'].get('content') or '', dict(usage))
            if not (result.error and choice.get('finish_reason') == 'length'):
                return result
        tries = f' in {attempt + 1} tries' if attempt else ''
        result.error = f'cut off at max_tokens={self.max_tokens}{tries} (reasoning counts toward it): {result.error}'
        return result


BACKENDS = {'claude': ClaudeBackend, 'gemini': GeminiBackend, 'qwen': QwenBackend}


def make_backend(name, **options):
    """A backend by name, with the options it takes (others are dropped)"""
    cls = BACKENDS[name]
    import inspect
    accepted = inspect.signature(cls.__init__).parameters
    return cls(**{k: v for k, v in options.items() if k in accepted and v is not None})
