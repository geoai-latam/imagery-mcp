"""Errores tipados del motor de imágenes."""

from __future__ import annotations


class ImageryError(ValueError):
    """Error tipado y honesto del motor (límites, sin escenas, banda irrecuperable)."""


class FuenteNoDisponible(ImageryError):
    """La fuente no entregó el dato (COG truncado, red caída, firma vencida): no es un error de
    la petición. El runner del kit lo marca `fuente_no_disponible`, así quien consume dice «no se
    pudo», no «parámetro inválido»."""

    codigo = "fuente_no_disponible"
