"""Simple link-budget helpers for OMA at the photodiode input."""

from oma_ber._validation import require_finite, require_non_negative


def pd_input_oma_dbm(
    tx_oma_dbm: float,
    losses_db: list[float] | tuple[float, ...],
    margin_db: float = 0.0,
) -> float:
    """Calculate photodiode-input OMA in dBm from TX OMA and dB losses.

    tx_oma_dbm is the transmitter OMA in dBm. losses_db and margin_db are
    power penalties in dB.
    """
    require_finite(tx_oma_dbm, "tx_oma_dbm")
    if not isinstance(losses_db, list | tuple):
        msg = "losses_db must be a list or tuple of dB losses."
        raise ValueError(msg)
    for loss_db in losses_db:
        require_non_negative(loss_db, "losses_db values")
    require_non_negative(margin_db, "margin_db")

    return tx_oma_dbm - sum(losses_db) - margin_db
