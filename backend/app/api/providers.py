import json

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select

from ..core.llm_factory import build_llm, resolve_reasoning
from ..db import get_session
from ..models import Agent, Provider
from ..schemas import ProviderCreate, ProviderOut, ProviderUpdate

router = APIRouter(prefix="/api/providers", tags=["providers"])


def mask_key(api_key: str) -> str:
    if len(api_key) <= 8:
        return "***"
    return api_key[:6] + "***" + api_key[-4:]


def _to_out(p: Provider) -> dict:
    item = ProviderOut.model_validate(
        {
            "id": p.id,
            "name": p.name,
            "provider_type": p.provider_type,
            "base_url": p.base_url,
            "model_name": p.model_name,
            "temperature_default": p.temperature_default,
            "reasoning_effort": p.reasoning_effort,
            "extra_llm_kwargs": json.loads(p.extra_llm_kwargs or "{}"),
            "enabled": p.enabled,
        }
    ).model_dump()
    return item


@router.get("")
def list_providers(session: Session = Depends(get_session)):
    rows = session.exec(select(Provider)).all()
    result = []
    for p in rows:
        item = _to_out(p)
        item["api_key"] = mask_key(p.api_key)
        result.append(item)
    return result


@router.post("")
def create_provider(body: ProviderCreate, session: Session = Depends(get_session)):
    data = body.model_dump()
    data["extra_llm_kwargs"] = json.dumps(data["extra_llm_kwargs"], ensure_ascii=False)
    provider = Provider(**data)
    session.add(provider)
    session.commit()
    session.refresh(provider)
    return _to_out(provider)


@router.get("/{provider_id}")
def get_provider(provider_id: int, session: Session = Depends(get_session)):
    provider = session.get(Provider, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="provider not found")
    item = _to_out(provider)
    item["api_key"] = provider.api_key   # 详情页回传完整 key（可编辑）
    return item


@router.patch("/{provider_id}")
def update_provider(provider_id: int, body: ProviderUpdate, session: Session = Depends(get_session)):
    provider = session.get(Provider, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="provider not found")
    data = body.model_dump(exclude_unset=True)
    if "api_key" in data and not data["api_key"]:
        data.pop("api_key")   # 空 key 视为不修改，防止前端留空时误清空
    if "extra_llm_kwargs" in data:
        data["extra_llm_kwargs"] = json.dumps(data["extra_llm_kwargs"], ensure_ascii=False)
    for field, value in data.items():
        setattr(provider, field, value)
    session.add(provider)
    session.commit()
    session.refresh(provider)
    return _to_out(provider)


@router.delete("/{provider_id}")
def delete_provider(provider_id: int, session: Session = Depends(get_session)):
    provider = session.get(Provider, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="provider not found")
    refs = session.exec(
        select(Agent).where(Agent.provider_id == provider_id)
    ).all()
    if refs:
        names = "、".join(a.name for a in refs[:5])
        raise HTTPException(
            status_code=400,
            detail=f"provider 正被 Agent「{names}」使用，请先解绑或删除对应 Agent",
        )
    session.delete(provider)
    session.commit()
    return {"ok": True}


@router.post("/{provider_id}/test")
def test_provider(provider_id: int, session: Session = Depends(get_session)):
    provider = session.get(Provider, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="provider not found")
    if not provider.enabled:
        raise HTTPException(status_code=400, detail=f"provider「{provider.name}」已禁用，请先启用")
    llm = build_llm(
        provider.base_url,
        provider.api_key,
        provider.model_name,
        provider.temperature_default,
        **resolve_reasoning(provider),
    )
    reply = llm.invoke("只回复两个字：成功")
    return {"reply": reply.content}