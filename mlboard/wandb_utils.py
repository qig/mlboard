"""W&B initialization helper with parameterized service links."""

import wandb


def init_wandb(project, services=None, **kwargs):
    """wandb.init wrapper that optionally adds service links to the run page.

    Args:
        project: W&B project name.
        services: Optional dict of {"Service Name": "http://host:port", ...}.
                  If provided, links appear in W&B run notes.
                  If None, no service links are added.
        **kwargs: Passed through to wandb.init().

    Returns:
        The wandb Run object.

    Example::

        # With service links (e.g. on a remote server with running services)
        run = init_wandb("my-project", services={
            "Viser 3D": "http://my-server:8080",
            "TensorBoard": "http://my-server:6006",
        })

        # Without service links (e.g. on Mac, pure training)
        run = init_wandb("my-project")
    """
    notes = kwargs.pop("notes", "")

    if services:
        lines = ["## Services"]
        for name, url in services.items():
            lines.append(f"- {name}: {url}")
        links = "\n".join(lines)
        full_notes = f"{links}\n\n{notes}" if notes else links
    else:
        full_notes = notes or ""

    init_kwargs = dict(project=project, **kwargs)
    if full_notes:
        init_kwargs["notes"] = full_notes

    run = wandb.init(**init_kwargs)

    if services:
        config_urls = {
            name.lower().replace(" ", "_") + "_url": url
            for name, url in services.items()
        }
        run.config.update(config_urls, allow_val_change=True)

    return run
