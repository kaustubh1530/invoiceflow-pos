"""
Supplier product mapping subpackage.

Stores verified relationships between a supplier's own item numbers and
AdvEntPOS catalog products (catalog_products.id).

Public surface:
    models.py       — SupplierProductMap ORM model
    repository.py   — lookup(), list_for_supplier(), create_mapping(),
                      update_mapping()
    exceptions      — DuplicateMappingError, CatalogProductNotFoundError
                      (re-exported from repository)
"""

from app.pos.matching.supplier_map.repository import (
    CatalogProductNotFoundError,
    DuplicateMappingError,
)

__all__ = ["DuplicateMappingError", "CatalogProductNotFoundError"]
