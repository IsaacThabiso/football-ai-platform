import json
from typing import Optional, Any
from datetime import datetime, timedelta


class InMemoryCache:
    def __init__(self):
        self._store = {}
        self._expiry = {}

    def get(self, key: str) -> Optional[Any]:
        if key in self._expiry and datetime.now() > self._expiry[key]:
            del self._store[key]
            del self._expiry[key]
            return None
        return self._store.get(key)

    def set(self, key: str, value: Any, ttl: int = 600) -> bool:
        self._store[key] = value
        self._expiry[key] = datetime.now() + timedelta(seconds=ttl)
        return True

    def delete(self, key: str) -> bool:
        self._store.pop(key, None)
        self._expiry.pop(key, None)
        return True

    def health_check(self) -> bool:
        return True


cache = InMemoryCache()
