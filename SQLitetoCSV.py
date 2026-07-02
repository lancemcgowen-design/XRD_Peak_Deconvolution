import os
import sqlite3
import csv

# ============================================================
# CONFIG: EDIT THESE AND THEN JUST PRESS RUN IN PYCHARM
# ============================================================

# 1) Path to your dense Stage-2 enums SQLite file
STAGE2_ENUMS_DB_PATH = r"al2o3_priority_sparse_lexi_stage2_enums.sqlite"

# 2) How many enumerations you want (best → worst)
#    > 0  : export at most this many
#    <= 0 : export ALL enumerations
STAGE2_EXPORT_MAX_ENUMS = 1000000  # ←-

# 3) Output CSV paths
STAGE2_OUT_ENUMS_CSV  = r"al2o3_priority_sparse_lexi_enums_topN.csv"
STAGE2_OUT_LINES_CSV  = r"al2o3_priority_sparse_lexi_enums_topN_lines.csv"

# 4) Scoring weights — MUST MATCH Stage-2
#    Stage-2 does: total_score = W_BIC * BIC + W_PEN * penalty
STAGE2_W_BIC      = 1.0
STAGE2_W_PENALTY  = 1.0


def stage2_export_run():
    """
    Export the top-N Stage-2 enumerations from a dense SQLite file into two CSVs.

    Requires tables:
        enum      : one row per enumeration
        enum_line : one row per peak line with (bp_rank, labeling_idx), plus (phase, hkl)

    Ranking logic
    -------------
    • If 'total_score' exists in enum:
          use it
    • else:
          total_score = STAGE2_W_BIC * BIC + STAGE2_W_PENALTY * penalty

    Output
    ------
    • STAGE2_OUT_ENUMS_CSV : enum rows + NEW column 'phase_hkl_list'
      (one string per enum: "phase(hkl)|phase(hkl)|...")

    • STAGE2_OUT_LINES_CSV : all enum_line rows for those exported enums
    """
    db_path = STAGE2_ENUMS_DB_PATH
    max_enums = int(STAGE2_EXPORT_MAX_ENUMS)
    out_enums_csv = STAGE2_OUT_ENUMS_CSV
    out_lines_csv = STAGE2_OUT_LINES_CSV

    print(f"[stage2_export] DB path       : {db_path}")
    print(f"[stage2_export] max_enums     : {max_enums} "
          f"({'ALL' if max_enums <= 0 else 'top N only'})")
    print(f"[stage2_export] out_enums_csv : {out_enums_csv}")
    print(f"[stage2_export] out_lines_csv : {out_lines_csv}")

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"[stage2_export] SQLite file not found: {db_path}")

    con = sqlite3.connect(db_path)
    try:
        cur = con.cursor()

        # ---------- sanity-check tables ----------
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in cur.fetchall()}
        print(f"[stage2_export] Tables in DB: {sorted(tables)}")

        if "enum" not in tables or "enum_line" not in tables:
            raise RuntimeError(
                "[stage2_export] Expected tables 'enum' and 'enum_line', "
                f"found: {sorted(tables)}"
            )

        # ---------- introspect enum schema ----------
        cur.execute("PRAGMA table_info(enum)")
        enum_cols_info = cur.fetchall()
        enum_colnames = [c[1] for c in enum_cols_info]
        print(f"[stage2_export] enum columns: {enum_colnames}")

        has_total_score = "total_score" in enum_colnames
        has_BIC = "BIC" in enum_colnames
        has_pen = "penalty" in enum_colnames

        if not has_total_score and not (has_BIC and has_pen):
            raise RuntimeError(
                "[stage2_export] 'enum' must contain either 'total_score' "
                "or both 'BIC' and 'penalty' to compute it."
            )

        # ---------- introspect enum_line schema (must have phase/hkl) ----------
        cur.execute("PRAGMA table_info(enum_line)")
        enum_line_cols = [r[1] for r in cur.fetchall()]
        if "phase" not in enum_line_cols or "hkl" not in enum_line_cols:
            raise RuntimeError(
                "[stage2_export] enum_line must contain columns 'phase' and 'hkl'. "
                f"Found: {enum_line_cols}"
            )

        # ---------- helpful indexes (the DB often has none; these avoid 'forever' joins) ----------
        # First run may take a bit to build; after that it's fast.
        print("[stage2_export] Ensuring indexes exist (enum_line(bp_rank,labeling_idx))...")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_enum_pair ON enum(bp_rank, labeling_idx)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_enum_line_pair ON enum_line(bp_rank, labeling_idx)")
        con.commit()

        # ---------- build SELECT and ORDER BY for ranking ----------
        if has_total_score:
            select_enum = "SELECT * FROM enum"
        else:
            select_enum = (
                f"SELECT *, (BIC*{STAGE2_W_BIC} + "
                f"penalty*{STAGE2_W_PENALTY}) AS total_score "
                f"FROM enum"
            )

        order_cols = []
        if "npeaks" in enum_colnames:
            order_cols.append("npeaks")
        order_cols.append("total_score")
        if "BIC" in enum_colnames:
            order_cols.append("BIC")
        if "bp_rank" in enum_colnames:
            order_cols.append("bp_rank")
        if "labeling_idx" in enum_colnames:
            order_cols.append("labeling_idx")

        if not order_cols:
            raise RuntimeError("[stage2_export] No usable ORDER BY columns were found in enum.")
        order_clause = ", ".join(f"e.{c}" for c in order_cols)

        # ============================================================
        # KEY FIX:
        #   1) Select top-N (bp_rank, labeling_idx) INTO a TEMP table
        #   2) Aggregate phase/hkl ONLY for those pairs (fast)
        #   3) Join the aggregation back onto the selected enums
        # ============================================================

        print("[stage2_export] Building TEMP table tmp_enum_export (selected bp_rank,labeling_idx)...")
        cur.execute("DROP TABLE IF EXISTS tmp_enum_export")

        if max_enums <= 0:
            cur.execute(f"""
                CREATE TEMP TABLE tmp_enum_export AS
                SELECT e.bp_rank AS bp_rank, e.labeling_idx AS labeling_idx
                FROM ({select_enum}) AS e
                ORDER BY {order_clause}
            """)
        else:
            cur.execute(f"""
                CREATE TEMP TABLE tmp_enum_export AS
                SELECT e.bp_rank AS bp_rank, e.labeling_idx AS labeling_idx
                FROM ({select_enum}) AS e
                ORDER BY {order_clause}
                LIMIT ?
            """, (max_enums,))

        cur.execute("CREATE INDEX IF NOT EXISTS tmp_enum_export_pair ON tmp_enum_export(bp_rank, labeling_idx)")
        con.commit()

        cur.execute("SELECT COUNT(*) FROM tmp_enum_export")
        n_sel = int(cur.fetchone()[0])
        print(f"[stage2_export] Selected enums: {n_sel}")

        if n_sel == 0:
            print("[stage2_export] No rows selected. Writing empty CSVs.")
            open(out_enums_csv, "w").close()
            open(out_lines_csv, "w").close()
            return

        # ---------- export enums with NEW phase_hkl_list column ----------
        # Format: lower(phase) + hkl (hkl already often includes parentheses).
        query_enum = f"""
            SELECT e.*,
                   COALESCE(a.phase_hkl_list, '') AS phase_hkl_list
            FROM ({select_enum}) AS e
            JOIN tmp_enum_export AS t
              ON e.bp_rank = t.bp_rank
             AND e.labeling_idx = t.labeling_idx
            LEFT JOIN (
                SELECT l.bp_rank AS bp_rank,
                       l.labeling_idx AS labeling_idx,
                       group_concat(
                           lower(COALESCE(l.phase,'')) ||
                           CASE
                             WHEN l.hkl IS NULL OR l.hkl = '' THEN ''
                             WHEN substr(l.hkl, 1, 1) = '(' THEN l.hkl
                             ELSE '(' || l.hkl || ')'
                           END,
                           '|'
                       ) AS phase_hkl_list
                FROM enum_line AS l
                JOIN tmp_enum_export AS t2
                  ON l.bp_rank = t2.bp_rank
                 AND l.labeling_idx = t2.labeling_idx
                GROUP BY l.bp_rank, l.labeling_idx
            ) AS a
              ON a.bp_rank = e.bp_rank
             AND a.labeling_idx = e.labeling_idx
            ORDER BY {order_clause}
        """

        print("[stage2_export] Writing enums CSV (with phase_hkl_list)...")
        cur.execute(query_enum)
        with open(out_enums_csv, "w", newline="") as f_enum:
            w_enum = csv.writer(f_enum)
            enum_colnames_runtime = [d[0] for d in cur.description]
            w_enum.writerow(enum_colnames_runtime)

            enum_rows_written = 0
            for row in cur:
                w_enum.writerow(row)
                enum_rows_written += 1

        print(f"[stage2_export] Wrote {enum_rows_written} enum rows to {out_enums_csv}")

        # ---------- export lines for ONLY selected enums ----------
        query_lines = """
            SELECT l.*
            FROM enum_line AS l
            JOIN tmp_enum_export AS t
              ON l.bp_rank = t.bp_rank
             AND l.labeling_idx = t.labeling_idx
        """

        print("[stage2_export] Writing enum_line CSV for selected enums...")
        cur.execute(query_lines)
        with open(out_lines_csv, "w", newline="") as f_lines:
            w_lines = csv.writer(f_lines)
            line_colnames_runtime = [d[0] for d in cur.description]
            w_lines.writerow(line_colnames_runtime)

            line_rows_written = 0
            for row in cur:
                w_lines.writerow(row)
                line_rows_written += 1

        print(f"[stage2_export] Wrote {line_rows_written} enum_line rows to {out_lines_csv}")
        print("[stage2_export] DONE.")

    finally:
        con.close()


if __name__ == "__main__":
    stage2_export_run()
