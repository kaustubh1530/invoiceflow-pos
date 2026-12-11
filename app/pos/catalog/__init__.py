"""
app.pos.catalog package.

Provides the local AdvEntPOS product catalog:
  models.py    — SQLAlchemy ORM model (CatalogProduct)
  database.py  — engine factory and session helpers
  validator.py — field-level normalization functions
  importer.py  — CSV → database importer (import_catalog)
"""
