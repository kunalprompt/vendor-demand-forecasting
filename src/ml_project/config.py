"""Settings for a run. Pydantic checks them before any work starts."""

import re
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _check_location(value: str) -> str:
    if value.endswith((".csv", ".parquet")) or re.fullmatch(r"[\w-]+\.[\w-]+\.[\w-]+", value):
        return value
    raise ValueError("must be a .csv or .parquet path, or a catalog.schema.table name")


Location = Annotated[str, AfterValidator(_check_location)]


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input: Location
    output: Location
    experiment: str = "vendor-demand-forecasting"
    horizon: int = Field(default=7, ge=1, le=90)  # days ahead to forecast

    # Assumptions about the data. Change these defaults if they are wrong for yours.
    missing_day_means_zero_orders: bool = True
    # With no stock and no orders, real demand is unknown. Set to False if customers can
    # still order items that are out of stock.
    ignore_out_of_stock_days: bool = True
