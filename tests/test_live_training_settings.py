"""A hand edit of the training settings in config.toml reaches the running service."""

from types import SimpleNamespace

from songe.config import Config, training_fingerprint
from songe.schedule import ModelScheduler


def edit(root, **values):
    """What a user does with an editor: the file changes, nothing else."""
    path = root / "config.toml"
    kept = [line for line in path.read_text().splitlines() if line.split(" =")[0] not in values]
    path.write_text("\n".join([f"{k} = {v}" for k, v in values.items()] + kept) + "\n")


async def test_the_service_follows_an_edit_of_a_training_setting(config, store):
    config.save(store.root)
    service = Config.load(store.root)  # what `songe serve` read when it started
    scheduler = ModelScheduler(service, store, SimpleNamespace())
    scheduler.returning = True  # a tick that stops right after looking at the file
    await scheduler.tick()
    assert scheduler.config.vocab_clip == 1.0
    edit(store.root, vocab_clip=0, learning_rate=2e-6)

    await scheduler.tick()

    assert scheduler.config.vocab_clip == 0 and scheduler.installation_config.vocab_clip == 0
    assert scheduler.config.learning_rate == 2e-6
    # What the next worker will read is what the service now compares with.
    assert training_fingerprint(scheduler.config) == training_fingerprint(Config.load(store.root))


async def test_the_selected_models_copy_follows_too_and_keeps_its_own_fields(config, store):
    from songe.models import registry

    config.save(store.root)
    registry.migrate(config, store)
    model = registry.entries(store)[0]["id"]
    service = Config.load(store.root)
    scheduler = ModelScheduler(service, store, SimpleNamespace())
    scheduler.select(model)
    scheduler.returning = True
    await scheduler.tick()
    own = scheduler.config.max_sequence
    edit(store.root, vocab_clip=0)

    await scheduler.tick()

    assert scheduler.config is not scheduler.installation_config
    assert scheduler.config.vocab_clip == 0 and scheduler.installation_config.vocab_clip == 0
    assert scheduler.config.max_sequence == own  # a per-model field is not touched


async def test_what_binds_the_service_is_read_at_start_only(config, store):
    config.save(store.root)
    service = Config.load(store.root)
    scheduler = ModelScheduler(service, store, SimpleNamespace())
    scheduler.returning = True
    await scheduler.tick()
    edit(store.root, upstream='"ollama"', learning='"hindsight"', port=1)

    await scheduler.tick()

    assert (scheduler.config.upstream, scheduler.config.learning, scheduler.config.port) == (
        service.upstream, service.learning, service.port,
    )
    assert scheduler.config.upstream != "ollama" or service.upstream == "ollama"


async def test_a_half_written_file_changes_nothing_and_is_looked_at_again(config, store):
    config.save(store.root)
    service = Config.load(store.root)
    scheduler = ModelScheduler(service, store, SimpleNamespace())
    scheduler.returning = True
    await scheduler.tick()
    (store.root / "config.toml").write_text("vocab_clip = \n")
    await scheduler.tick()
    assert scheduler.config.vocab_clip == 1.0
    edit(store.root, vocab_clip=0)
    (store.root / "config.toml").write_text("vocab_clip = 0\n")
    await scheduler.tick()
    assert scheduler.config.vocab_clip == 0


async def test_without_a_file_nothing_is_replaced(config, store):
    config.vocab_clip = 0.25  # set in memory only, as tests and `songe init` flows do
    scheduler = ModelScheduler(config, store, SimpleNamespace())
    scheduler.returning = True
    await scheduler.tick()
    assert scheduler.config.vocab_clip == 0.25
