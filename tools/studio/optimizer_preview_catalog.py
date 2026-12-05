"""Stateless map viewer adapter. No native catalog, solver or persisted job."""
class PreviewOnlyError(RuntimeError):
    pass


class PreviewCatalog:
    __slots__=()

    @staticmethod
    def status():
        return dict(mode='read-only-preview', actions=[], catalog_open=False, solver_available=False)

    @staticmethod
    def preview(pgm, yaml):
        from optimizer_map_routes import prepare_map
        return prepare_map(pgm,yaml).public()

    @staticmethod
    def create(*args, **kwargs):
        raise PreviewOnlyError('Preparing jobs is unavailable in this read-only preview.')

    @staticmethod
    def action(*args, **kwargs):
        raise PreviewOnlyError('Worker actions are unavailable in this read-only preview.')
