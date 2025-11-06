import sqlite3
import pandas as pd
import numpy as np
from loguru import logger
import uuid


class SQLiteOperations:
    def __init__(self, db_name):
        self.db_name = db_name
        self.ensure_db_exists()

    def ensure_db_exists(self):
        try:
            conn = sqlite3.connect(self.db_name)
            conn.close()
            logger.info(f"Connected to existing database: {self.db_name}")
        except sqlite3.Error as e:
            logger.info(f"Error connecting to database: {e}")
            logger.info(f"Creating new database: {self.db_name}")
            try:
                conn = sqlite3.connect(self.db_name)
                conn.close()
                logger.info(f"New database created: {self.db_name}")
            except sqlite3.Error as e:
                logger.info(f"Error creating new database: {e}")

    def create_table(self, table_name, columns):
        try:
            conn = sqlite3.connect(self.db_name)
            cursor = conn.cursor()

            columns_def = ", ".join([f"{col} {type}" for col, type in columns.items()])
            query = f"""CREATE TABLE IF NOT EXISTS {table_name}
                        (id INTEGER PRIMARY KEY AUTOINCREMENT, {columns_def})"""

            cursor.execute(query)
            conn.commit()
            logger.info(f"Table '{table_name}' created successfully")
        except sqlite3.Error as e:
            logger.info(f"Error creating table: {e}")
        finally:
            conn.close()

    def insert_record(self, table_name, record):
        try:
            conn = sqlite3.connect(self.db_name)
            cursor = conn.cursor()

            columns = ", ".join(record.keys())
            placeholders = ", ".join(["?" for _ in record])
            query = f"""INSERT INTO {table_name} ({columns})
                        VALUES ({placeholders})"""

            cursor.execute(query, tuple(record.values()))
            conn.commit()
            logger.info(f"Record inserted into '{table_name}' successfully")
        except sqlite3.Error as e:
            logger.info(f"Error inserting record: {e}")
        finally:
            conn.close()

    def read_records(self, table_name):
        try:
            conn = sqlite3.connect(self.db_name)
            cursor = conn.cursor()

            cursor.execute(f"SELECT * FROM {table_name}")
            rows = cursor.fetchall()
            return rows
        except sqlite3.Error as e:
            logger.info(f"Error reading records: {e}")
            return []
        finally:
            conn.close()

    def update_record(self, table_name, id, record, where_field="id"):
        try:
            conn = sqlite3.connect(self.db_name)
            cursor = conn.cursor()
            set_clause = ", ".join([f"{col} = ?" for col in record.keys()])
            query = f"""UPDATE {table_name}
                        SET {set_clause}
                        WHERE {where_field} = ?"""

            cursor.execute(query, tuple(record.values()) + (id,))
            conn.commit()
            logger.info(f"Record with ID {id} updated in '{table_name}' successfully")
        except sqlite3.Error as e:
            logger.info(f"Error updating record: {e}")
        finally:
            conn.close()

    def delete_record(self, table_name, id):
        try:
            conn = sqlite3.connect(self.db_name)
            cursor = conn.cursor()

            cursor.execute(f"DELETE FROM {table_name} WHERE id = ?", (id,))
            conn.commit()
            logger.info(f"Record with ID {id} deleted from '{table_name}' successfully")
        except sqlite3.Error as e:
            logger.info(f"Error deleting record: {e}")
        finally:
            conn.close()

    def table_exists(self, table_name):
        try:
            conn = sqlite3.connect(self.db_name)
            cursor = conn.cursor()
            cursor.execute(
                f"SELECT name FROM sqlite_master WHERE type='table' AND name='{table_name}'"
            )
            return cursor.fetchone() is not None
        except sqlite3.Error as e:
            logger.info(f"Error checking if table exists: {e}")
            return False
        finally:
            conn.close()


class DataFrameSQLiteOperations:
    def __init__(self, sqlite_ops):
        self.sqlite_ops = sqlite_ops

    @staticmethod
    def get_sqlite_type(dtype):
        if pd.api.types.is_integer_dtype(dtype):
            return "INTEGER"
        elif pd.api.types.is_float_dtype(dtype):
            return "REAL"
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            return "TIMESTAMP"
        else:
            return "TEXT"

    def create_table_from_df(self, table_name, df):
        columns = {col: self.get_sqlite_type(df[col].dtype) for col in df.columns}
        self.sqlite_ops.create_table(table_name, columns)

    def update_df_to_table(self, table_name, df):
        if not self.sqlite_ops.table_exists(table_name):
            self.create_table_from_df(table_name, df)
        try:
            conn = sqlite3.connect(self.sqlite_ops.db_name)
            df.to_sql(table_name, conn, if_exists="append", index=False)
            logger.info(f"DataFrame successfully updated to table '{table_name}'")
        except sqlite3.Error as e:
            logger.info(f"Error updating DataFrame to table: {e}")
        finally:
            conn.close()

    def read_table_to_df(self, table_name):
        try:
            conn = sqlite3.connect(self.sqlite_ops.db_name)
            query = f"SELECT * FROM {table_name}"
            df = pd.read_sql_query(query, conn)
            return df
        except sqlite3.Error as e:
            logger.info(f"Error reading table to DataFrame: {e}")
            return None
        finally:
            conn.close()


class ConfigManager:
    """
    DB operations for managing configurations in SQLite database
    """

    def __init__(self, sqlite_ops: SQLiteOperations):
        self.db_ops = sqlite_ops 
        self.table_name = "configurations"
        self.ensure_table_exists()

    def ensure_table_exists(self):
        if not self.db_ops.table_exists(self.table_name):
            columns = {
                "uuid": "TEXT NOT NULL UNIQUE",
                "project_name": "TEXT NOT NULL",
                "pixels_to_um": "REAL",
                "threshold_func": "TEXT",
                "filter_func": "TEXT",
                "opening_no_opening": "BOOLEAN",
                "opening_kernel_size": "INTEGER",
                "opening_iteration": "INTEGER",
                "dilate_kernel_size": "INTEGER",
                "dilate_iteration": "INTEGER",
                "distance_mask_size": "INTEGER",
                "created_at": "TIMESTAMP DEFAULT CURRENT_TIMESTAMP",
            }
            self.db_ops.create_table(self.table_name, columns)

    def save_config(self, project_name, config):
        config_uuid = str(uuid.uuid4())
        record = {
            "uuid": config_uuid,
            "project_name": project_name,
            "pixels_to_um": config["pixels_to_um"],
            "threshold_func": config["threshold_func"],
            "filter_func": config["filter_func"],
            "opening_no_opening": config["opening"]["no_opening"],
            "opening_kernel_size": config["opening"]["kernel_size"],
            "opening_iteration": config["opening"]["iteration"],
            "dilate_kernel_size": config["dilate"]["kernel_size"],
            "dilate_iteration": config["dilate"]["iteration"],
            "distance_mask_size": config["distance_mask_size"],
        }
        try:
            self.db_ops.insert_record(self.table_name, record)
            return config_uuid, None
        except Exception as e:
            return None, f"Error saving configuration: {str(e)}"

    def update_config(self, config_uuid, config):
        record = {
            "pixels_to_um": config["pixels_to_um"],
            "threshold_func": config["threshold_func"],
            "filter_func": config["filter_func"],
            "opening_no_opening": config["opening"]["no_opening"],
            "opening_kernel_size": config["opening"]["kernel_size"],
            "opening_iteration": config["opening"]["iteration"],
            "dilate_kernel_size": config["dilate"]["kernel_size"],
            "dilate_iteration": config["dilate"]["iteration"],
            "distance_mask_size": config["distance_mask_size"],
        }
        try:
            logger.warning(f"Updating record: {config_uuid} - {record}")
            self.db_ops.update_record(self.table_name, config_uuid, record, where_field="uuid")
            return True, None
        except Exception as e:
            return False, f"Error updating configuration: {str(e)}"

    def get_all_configs(self) -> pd.DataFrame :
        rows = self.db_ops.read_records(self.table_name)
        configs = []
        for row in rows:
            config = self._row_to_config(row)
            configs.append(config)
        if not configs:
            return pd.DataFrame()
        df = pd.DataFrame(configs)
        # Ensure the DataFrame has all expected columns, even if some configs are missing certain fields
        expected_columns = ['uuid', 'project_name', 'pixels_to_um', 'threshold_func', 'filter_func',
                            'opening', 'dilate', 'distance_mask_size', 'created_at']
        for col in expected_columns:
            if col not in df.columns:
                df[col] = None
        
        # Reorder columns to match the expected structure
        df = df[expected_columns]
        return df

    def get_config_by_uuid(self, config_uuid):
        rows = self.db_ops.read_records(self.table_name)
        for row in rows:
            if row[1] == config_uuid:  # Assuming UUID is the second column
                return self._row_to_config(row)
        return None

    def get_uuid_by_project_name(self, project_name):
        rows = self.db_ops.read_records(self.table_name)
        for row in rows:
            if row[2] == project_name:  # Assuming project_name is the third column
                return row[1]  # Return the UUID
        return None

    def _row_to_config(self, row):
        return {
            "uuid": row[1],
            "project_name": row[2],
            "pixels_to_um": row[3],
            "threshold_func": row[4],
            "filter_func": row[5],
            "opening": {
                "no_opening": bool(row[6]),
                "kernel_size": row[7],
                "iteration": row[8],
            },
            "dilate": {"kernel_size": row[9], "iteration": row[10]},
            "distance_mask_size": row[11],
        }

# Example usage
if __name__ == "__main__":
    # Initialize SQLite operations
    sqlite_ops = SQLiteOperations("database.db")

    # Initialize DataFrame operations
    df_ops = DataFrameSQLiteOperations(sqlite_ops)

    # Create a sample DataFrame
    df = pd.DataFrame(
        {
            "name": ["John Doe", "Jane Smith", "Mike Johnson"],
            "age": [30, 25, 35],
            "salary": [5000.0, 4000.0, 6000.0],
            "hire_date": pd.to_datetime(["2020-01-15", "2021-03-20", "2019-11-10"]),
        }
    )

    # Update the DataFrame to the database table
    df_ops.update_df_to_table("employees", df)

    # Read the table back into a DataFrame
    result_df = df_ops.read_table_to_df("employees")
    logger.info("Initial DataFrame:")
    logger.info(result_df)

    # Use SQLite operations to insert a new record
    sqlite_ops.insert_record(
        "employees",
        {"name": "Sarah Lee", "age": 28, "salary": 4800.0, "hire_date": "2022-05-01"},
    )

    # Read the updated table
    updated_df = df_ops.read_table_to_df("employees")
    logger.info("\nUpdated DataFrame after inserting a new record:")
    logger.info(updated_df)

    # Use SQLite operations to update a record
    sqlite_ops.update_record(
        "employees",
        1,
        {"name": "John Doe", "age": 31, "salary": 5500.0, "hire_date": "2020-01-15"},
    )

    # Read the final updated table
    final_df = df_ops.read_table_to_df("employees")
    logger.info("\nFinal DataFrame after updating a record:")
    logger.info(final_df)
