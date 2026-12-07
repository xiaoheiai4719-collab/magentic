import asyncio
import inspect
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
)
from typing import Any, Generic, ParamSpec, TypeVar, cast
from uuid import uuid4

from magentic.logger import logfire
from magentic.streaming import CachedAsyncIterable, CachedIterable

T = TypeVar("T")
P = ParamSpec("P")


class _FutureLikeBridge(asyncio.Future[T]):
    """Let gather use a native Future without bypassing the source's cancel hook."""

    def __init__(self, source: asyncio.Future[T]):
        super().__init__()
        try:
            get_loop = source.get_loop
        except AttributeError:
            # Match asyncio's fallback for legacy Future-like objects.
            source_loop = getattr(source, "_loop")  # noqa: B009
        else:
            source_loop = get_loop()
        if source_loop is not self.get_loop():
            msg = "The future belongs to a different event loop"
            raise ValueError(msg)
        self._source = source
        source.add_done_callback(self._complete)

    def _complete(self, source: asyncio.Future[T]) -> None:
        if source.cancelled():
            try:
                source.result()
            except asyncio.CancelledError as error:
                super().cancel(msg=error.args[0] if error.args else None)
            return

        error = source.exception()
        if error is None:
            self.set_result(source.result())
        else:
            self.set_exception(error)

    def cancel(self, msg: str | None = None) -> bool:
        # The source may stay pending while its producer finishes cleanup.
        return not self.done() and self._source.cancel(msg=msg)


def _create_unique_id() -> str:
    # Mistral requires length of 9 chars for tool call IDs
    # OpenAI allows max length of 29 chars
    # Take last 9 chars so testing can use incremental IDs
    return uuid4().hex[-9:]


class FunctionCall(Generic[T]):
    """A function with arguments supplied.

    Calling the instance will call the function with the supplied arguments.
    """

    def __init__(self, function: Callable[P, T], *args: P.args, **kwargs: P.kwargs):
        self._function = function
        self._args = args
        self._kwargs = kwargs

        # Used to correlate function call with result on serialization
        self._unique_id = _create_unique_id()

    def __call__(self) -> T:
        with logfire.span(
            f"Executing function call {self._function.__name__}", **self.arguments
        ):
            return self._function(*self._args, **self._kwargs)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, type(self)):
            return NotImplemented
        return (
            type(self) is type(other)
            and self._function == other._function
            and self._args == other._args
            and self._kwargs == other._kwargs
        )

    def __repr__(self) -> str:
        args_kwargs_repr = ", ".join(
            [
                *(repr(arg) for arg in self._args),
                *(f"{key}={value!r}" for key, value in self._kwargs.items()),
            ]
        )
        return f"{type(self).__name__}({self._function!r}, {args_kwargs_repr})"

    @property
    def function(self):
        return self._function

    @property
    def arguments(self) -> dict[str, Any]:
        signature = inspect.signature(self._function)
        bound_args = signature.bind(*self._args, **self._kwargs)
        return bound_args.arguments.copy()


class ParallelFunctionCall(Generic[T]):
    """A collection of FunctionCalls that can be made concurrently."""

    def __init__(self, function_calls: Iterable[FunctionCall[T]]):
        self._function_calls = CachedIterable(function_calls)

    def __call__(self) -> tuple[T, ...]:
        with logfire.span("Executing parallel function call"):
            return tuple(function_call() for function_call in self._function_calls)

    def __iter__(self) -> Iterator[FunctionCall[T]]:
        yield from self._function_calls


# TODO: Separate type vars for awaitable and non-awaitable results to fix typing?
class AsyncParallelFunctionCall(Generic[T]):
    """Async version of `ParallelFunctionCall`."""

    def __init__(self, function_calls: AsyncIterable[FunctionCall[Awaitable[T] | T]]):
        self._function_calls = CachedAsyncIterable(function_calls)

    async def __call__(self) -> tuple[T, ...]:
        with logfire.span("Executing async parallel function call"):
            results: dict[int, T] = {}
            tasks: dict[int, asyncio.Future[T]] = {}
            # Keep originals alive so identity keys cannot be reused.
            wrapped: dict[int, tuple[Awaitable[T], asyncio.Future[T]]] = {}
            async for function_call in self._function_calls:
                index = len(results) + len(tasks)
                result = function_call()
                if inspect.isawaitable(result):
                    if asyncio.isfuture(result) and not isinstance(
                        result, asyncio.Future
                    ):
                        key = id(result)
                        if key not in wrapped:
                            # gather's cancellation handling assumes a native Future.
                            wrapped[key] = (
                                result,
                                _FutureLikeBridge(cast("asyncio.Future[T]", result)),
                            )
                        tasks[index] = wrapped[key][1]
                    else:
                        tasks[index] = asyncio.ensure_future(result)
                else:
                    results[index] = result

            # Pass each Future to gather once, so one batch cancellation calls
            # its cancel hook once even when it fills multiple result slots.
            unique_tasks = tuple(dict.fromkeys(tasks.values()))
            resolved = dict(
                zip(unique_tasks, await asyncio.gather(*unique_tasks), strict=True)
            )
            results.update((index, resolved[task]) for index, task in tasks.items())
            return tuple(results[index] for index in range(len(results)))

    async def __aiter__(self) -> AsyncIterator[FunctionCall[Awaitable[T] | T]]:
        async for function_call in self._function_calls:
            yield function_call
