"""Отдельное уведомление о прогреве локальной модели эмбеддингов."""

from __future__ import annotations

_WARMUP_NOTICE_HTML = """
<style>
.adl-warmup-notice {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  margin: 0.35rem 0 0.75rem 0;
  padding: 0.55rem 0.75rem;
  border: 1px solid rgba(49, 130, 206, 0.35);
  border-radius: 10px;
  background: rgba(49, 130, 206, 0.08);
  font-size: 0.9rem;
  line-height: 1.35;
}
.adl-warmup-spinner {
  width: 1rem;
  height: 1rem;
  flex: 0 0 auto;
  border: 2px solid rgba(49, 130, 206, 0.25);
  border-top-color: #1f77b4;
  border-radius: 50%;
  animation: adl-warmup-spin 0.8s linear infinite;
}
@keyframes adl-warmup-spin {
  to { transform: rotate(360deg); }
}
</style>
<div class="adl-warmup-notice">
  <span class="adl-warmup-spinner" aria-hidden="true"></span>
  <span>Прогревается локальная модель эмбеддингов… Первый поиск может занять немного больше времени.</span>
</div>
"""


def render_warmup_notice(container) -> None:
    """Показывает уведомление в переданный placeholder/контейнер."""
    container.markdown(_WARMUP_NOTICE_HTML, unsafe_allow_html=True)
