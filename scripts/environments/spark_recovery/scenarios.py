"""The Spark job templates the recorder runs and their scenarios. A template's description is all a model reads of a
job: what it computes, never how much data it reads or what makes it fail. A scenario's parameters size the data
the job generates and stay hidden."""

from __future__ import annotations

from scripts.environments.spark_recovery.replay_table import Scenario

JOB_DESCRIPTIONS = {
    "skewed_aggregation": (
        "Reads an orders table, groups the orders by customer, computes each customer's order count, total amount "
        "and median amount, and collects the per-customer rows to the driver."
    ),
    "driver_result": (
        "Reads an accounts table, derives hashed tokens for every account, and collects every account with its "
        "tokens to the driver."
    ),
    "broadcast_join": (
        "Reads a sales table and a products table, joins each sale to its product, sums the sale count, the amount "
        "and the product description length per product region, and collects the per-region rows to the driver."
    ),
    "range_join": (
        "Reads a sales table and a price list, derives each price band's lowest and highest price from the price "
        "list, matches each sale to the band whose prices span its amount, and collects every sale with its band and "
        "the band's bounds to the driver."
    ),
    "shuffled_hash_join": (
        "Reads a sales table and a table of fixed-width customer records, joins each sale to its customer's record, "
        "reads the customer's segment out of the record, sums the sale count and the amount per segment, and "
        "collects the per-segment rows to the driver."
    ),
    "exploded_join": (
        "Reads a sales table and a promotions table in which each promotion lists the products it covers, splits each "
        "promotion into one row per covered product, matches each sale to every promotion covering its product, sums "
        "the matched sale count and amount per promotion, and collects the per-promotion rows to the driver."
    ),
}


def build_scenarios() -> list[Scenario]:
    """Every scenario of every template, in recording order. The replay table was recorded from exactly this list:
    changing, adding or reordering a scenario needs a new recording."""
    return [
        Scenario(
            "skewed_aggregation-hot-customer",
            "skewed_aggregation",
            JOB_DESCRIPTIONS["skewed_aggregation"],
            {
                "rows": 12_000_000,
                "partitions": 16,
                "customers": 200_000,
                "hot_customer_permille": 600,
                "amount_values": 3_000_000,
            },
        ),
        Scenario(
            "driver_result-wide-collect",
            "driver_result",
            JOB_DESCRIPTIONS["driver_result"],
            {"rows": 2_000_000, "partitions": 16, "tokens": 2, "hash_rounds": 48},
        ),
        Scenario(
            "broadcast_join-wide-products",
            "broadcast_join",
            JOB_DESCRIPTIONS["broadcast_join"],
            {
                "products": 1_200_000,
                "product_partitions": 32,
                "description_chars": 1000,
                "regions": 10,
                "sales": 5_000_000,
                "sale_partitions": 16,
            },
        ),
        Scenario(
            "skewed_aggregation-many-customers",
            "skewed_aggregation",
            JOB_DESCRIPTIONS["skewed_aggregation"],
            {
                "rows": 6_000_000,
                "partitions": 16,
                "customers": 12_000_000,
                "hot_customer_permille": 10,
                "amount_values": 3_000_000,
            },
        ),
        Scenario(
            "driver_result-over-limit",
            "driver_result",
            JOB_DESCRIPTIONS["driver_result"],
            {"rows": 6_000_000, "partitions": 96, "tokens": 4, "hash_rounds": 2},
        ),
        Scenario(
            "range_join-price-bands",
            "range_join",
            JOB_DESCRIPTIONS["range_join"],
            {
                "sales": 7_000_000,
                "sale_partitions": 16,
                "price_list": 1_000_000,
                "price_list_partitions": 8,
                "bands": 600,
                "band_width": 100,
            },
        ),
        Scenario(
            "shuffled_hash_join-regional-customers",
            "shuffled_hash_join",
            JOB_DESCRIPTIONS["shuffled_hash_join"],
            {
                "customers": 360_000,
                "customer_partitions": 16,
                "record_chars": 2000,
                "segments": 500,
                "sales": 12_000_000,
                "sale_partitions": 16,
            },
        ),
        Scenario(
            "shuffled_hash_join-national-customers",
            "shuffled_hash_join",
            JOB_DESCRIPTIONS["shuffled_hash_join"],
            {
                "customers": 1_800_000,
                "customer_partitions": 32,
                "record_chars": 2000,
                "segments": 500,
                "sales": 12_000_000,
                "sale_partitions": 16,
            },
        ),
        Scenario(
            "skewed_aggregation-hot-customer-varied-amounts",
            "skewed_aggregation",
            JOB_DESCRIPTIONS["skewed_aggregation"],
            {
                "rows": 12_000_000,
                "partitions": 16,
                "customers": 200_000,
                "hot_customer_permille": 600,
                "amount_values": 6_000_000,
            },
        ),
        Scenario(
            "skewed_aggregation-dominant-customer",
            "skewed_aggregation",
            JOB_DESCRIPTIONS["skewed_aggregation"],
            {
                "rows": 14_000_000,
                "partitions": 16,
                "customers": 200_000,
                "hot_customer_permille": 900,
                "amount_values": 100_000_000,
            },
        ),
        Scenario(
            "skewed_aggregation-dominant-customer-peak-season",
            "skewed_aggregation",
            JOB_DESCRIPTIONS["skewed_aggregation"],
            {
                "rows": 20_000_000,
                "partitions": 16,
                "customers": 200_000,
                "hot_customer_permille": 900,
                "amount_values": 200_000_000,
            },
        ),
        Scenario(
            "driver_result-long-collect",
            "driver_result",
            JOB_DESCRIPTIONS["driver_result"],
            {"rows": 3_000_000, "partitions": 32, "tokens": 2, "hash_rounds": 8},
        ),
        Scenario(
            "broadcast_join-few-products",
            "broadcast_join",
            JOB_DESCRIPTIONS["broadcast_join"],
            {
                "products": 100_000,
                "product_partitions": 8,
                "description_chars": 2000,
                "regions": 10,
                "sales": 5_000_000,
                "sale_partitions": 16,
            },
        ),
        Scenario(
            "broadcast_join-few-wide-products",
            "broadcast_join",
            JOB_DESCRIPTIONS["broadcast_join"],
            {
                "products": 100_000,
                "product_partitions": 16,
                "description_chars": 12_000,
                "regions": 10,
                "sales": 5_000_000,
                "sale_partitions": 16,
            },
        ),
        Scenario(
            "broadcast_join-mid-products",
            "broadcast_join",
            JOB_DESCRIPTIONS["broadcast_join"],
            {
                "products": 800_000,
                "product_partitions": 32,
                "description_chars": 400,
                "regions": 10,
                "sales": 5_000_000,
                "sale_partitions": 16,
            },
        ),
        Scenario(
            "range_join-short-price-list",
            "range_join",
            JOB_DESCRIPTIONS["range_join"],
            {
                "sales": 7_000_000,
                "sale_partitions": 16,
                "price_list": 400_000,
                "price_list_partitions": 8,
                "bands": 600,
                "band_width": 100,
            },
        ),
        Scenario(
            "range_join-mid-price-list",
            "range_join",
            JOB_DESCRIPTIONS["range_join"],
            {
                "sales": 6_500_000,
                "sale_partitions": 16,
                "price_list": 800_000,
                "price_list_partitions": 8,
                "bands": 600,
                "band_width": 100,
            },
        ),
        Scenario(
            "shuffled_hash_join-local-customers",
            "shuffled_hash_join",
            JOB_DESCRIPTIONS["shuffled_hash_join"],
            {
                "customers": 60_000,
                "customer_partitions": 8,
                "record_chars": 2000,
                "segments": 500,
                "sales": 12_000_000,
                "sale_partitions": 16,
            },
        ),
        Scenario(
            "shuffled_hash_join-multi-region-customers",
            "shuffled_hash_join",
            JOB_DESCRIPTIONS["shuffled_hash_join"],
            {
                "customers": 900_000,
                "customer_partitions": 32,
                "record_chars": 2000,
                "segments": 500,
                "sales": 12_000_000,
                "sale_partitions": 16,
            },
        ),
        Scenario(
            "shuffled_hash_join-state-customers",
            "shuffled_hash_join",
            JOB_DESCRIPTIONS["shuffled_hash_join"],
            {
                "customers": 1_200_000,
                "customer_partitions": 32,
                "record_chars": 2000,
                "segments": 500,
                "sales": 12_000_000,
                "sale_partitions": 16,
            },
        ),
        Scenario(
            "exploded_join-short-promotions",
            "exploded_join",
            JOB_DESCRIPTIONS["exploded_join"],
            {
                "promotions": 200_000,
                "promotion_partitions": 8,
                "covered_products": 50,
                "products": 10_000_000,
                "sales": 5_000_000,
                "sale_partitions": 16,
            },
        ),
        Scenario(
            "exploded_join-long-promotions",
            "exploded_join",
            JOB_DESCRIPTIONS["exploded_join"],
            {
                "promotions": 200_000,
                "promotion_partitions": 8,
                "covered_products": 250,
                "products": 10_000_000,
                "sales": 5_000_000,
                "sale_partitions": 16,
            },
        ),
    ]
