import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from xinference_client import AsyncRESTfulClient, XinferenceAPIError


@pytest.mark.asyncio
async def test_list_models_and_explicit_close():
    model = {"id": "test-model", "model_type": "LLM"}

    async def list_models(request):
        return web.json_response({"data": [model]})

    async def cluster_auth(request):
        return web.json_response({"auth": False})

    app = web.Application()
    app.router.add_get("/v1/cluster/auth", cluster_auth)
    app.router.add_get("/v1/models", list_models)
    runner = web.AppRunner(app)
    await runner.setup()
    client = None
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        client = AsyncRESTfulClient(f"http://127.0.0.1:{port}")
        session = client.session
        assert await client.list_models() == {"test-model": model}
        await client.close()
        assert session.closed
        assert client.session is None
        await client.close()
    finally:
        if client is not None:
            await client.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_list_models_preserves_http_error_details():
    async def cluster_auth(request):
        return web.json_response({"auth": False})

    async def list_models(request):
        return web.json_response(
            {
                "error": {
                    "message": "Too many requests",
                    "code": "rate_limit_exceeded",
                }
            },
            status=429,
            headers={"Retry-After": "7"},
        )

    app = web.Application()
    app.router.add_get("/v1/cluster/auth", cluster_auth)
    app.router.add_get("/v1/models", list_models)
    server = TestServer(app)
    client = None
    try:
        await server.start_server()
        client = AsyncRESTfulClient(str(server.make_url("/")))
        with pytest.raises(XinferenceAPIError) as exc_info:
            await client.list_models()

        error = exc_info.value
        assert isinstance(error, RuntimeError)
        assert error.status_code == 429
        assert error.code == "rate_limit_exceeded"
        assert error.headers.get("Retry-After") == "7"
    finally:
        if client is not None:
            await client.close()
        await server.close()
