import io
import tempfile
from pathlib import Path
from typing import Annotated, Literal

from PIL import Image
from PIL.ImageFile import ImageFile
from func_to_web import run
from pydantic import BaseModel, Field, ConfigDict
from func_to_web.types import DataFile, FileResponse

import matplotlib.pyplot as plt
import polars as pl
from agents import Agent, RunContextWrapper, Runner, set_tracing_disabled, function_tool
from tabulate import tabulate

set_tracing_disabled(True)


class CSVResult(BaseModel):
    plot: Annotated[str | None, Field(description='Path to a generated plot file if needed')]
    answer: Annotated[str, Field(description='Answer to the question')]


class DataContext(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    df: pl.LazyFrame
    result_path: Path
    plot_path: Path


@function_tool
def analyse_query(wrapper: RunContextWrapper[DataContext], user_question: str) -> str:
    """
    Analyses the query and the data file and returns instructions to perform the SQL query.

    Args:
        user_question: The natural language question from the user

    Returns:
        Instructions to perform the SQL query
    """
    df = wrapper.context.df

    # Get a head df for context
    head_df = df.head(5).collect()
    preview = tabulate(head_df, headers=head_df.columns, tablefmt='pipe', showindex=False)
    print('== preview ==')
    print(preview)

    return f"""To answer this question, you need to generate a SQL query.
    Available columns in the data: {', '.join(head_df.columns)}
    
    Here is a preview of the first rows of the data file:
    {preview}

    Generate a SELECT statement that answers: "{user_question}"

    Use the table name 'data' in your SQL query.
    Example: SELECT column1, SUM(column2) FROM data WHERE condition GROUP BY column1

    After generating the SQL, call execute_sql_query with your SQL statement.
    """


@function_tool
def execute_sql_query(wrapper: RunContextWrapper[DataContext], sql_query: str) -> str:
    """
    Execute a SQL query on the loaded data and save results to result.csv.

    Args:
        sql_query: Valid SQL SELECT statement to execute

    Returns:
        Markdown representation of the resulting dataframe that can be used to answer the user question.
    """
    df = wrapper.context.df
    print('sql query:', sql_query)

    with pl.SQLContext(data=df.collect(), eager=True) as sql_ctx:
        result_df = sql_ctx.execute(sql_query)

    # We save the result dataframe
    result_df.write_csv(wrapper.context.result_path)

    # We return the markdown representation
    markdown = tabulate(result_df, headers=result_df.collect_schema().names(), tablefmt='pipe', showindex=False)
    print('== Resulting markdown ==')
    print(markdown)
    return markdown


@function_tool
def create_visualization(
        wrapper: RunContextWrapper[DataContext],
        chart_type: Literal['auto', 'line', 'bar', 'pie', 'scatter', 'grouped_bar'] = 'auto',
        x_column: str = '',
        y_column: str = '',
        group_column: str = '',
        title: str = 'Data Visualization',
) -> str:
    """
    Create a visualization from result.csv and save as plot.png.

    Args:
        chart_type: Type of chart - "line", "bar", "pie", "scatter", "grouped_bar", or "auto"
        x_column: Column name for x-axis (optional, uses first column if not specified)
        y_column: Column name for y-axis (optional, uses second column if not specified)
        group_column: For grouped_bar, column to group by (optional)
        title: Title for the chart

    Returns:
        The full path of the generated plot.

    Chart Types:
    - line: Evolution over time, trends
    - bar: Simple comparisons
    - pie: Distribution, market share, proportions
    - scatter: Correlation, relationship between two variables
    - grouped_bar: Multi-factor comparisons (e.g., sales by product AND store)
    """
    result_csv_path = wrapper.context.result_path
    df = pl.read_csv(result_csv_path)

    # Auto-detect columns if not specified
    columns = df.columns
    if not x_column:
        x_column = columns[0]
    if not y_column:
        y_column = columns[1] if len(columns) > 1 else columns[0]

    # Extract data
    x_data = df[x_column].to_list()
    y_data = df[y_column].to_list()

    # Auto-detect chart type if needed
    if chart_type == 'auto':
        # Simple heuristics for auto-detection
        num_cols = len(columns)

        # If 3+ columns, might be grouped data
        if num_cols >= 3 and group_column:
            chart_type = 'grouped_bar'
        # If asking about distribution/proportions (single aggregated column)
        elif num_cols == 2 and len(df) <= 10:
            chart_type = 'pie'
        # If x-axis looks like dates
        elif any(keyword in x_column.lower() for keyword in ['date', 'month', 'year', 'day']):
            chart_type = 'line'
        else:
            chart_type = 'bar'

    # Create plot
    plt.figure(figsize=(10, 6))

    if chart_type == 'line':
        plt.plot(x_data, y_data, marker='o', linewidth=2, markersize=6)
        plt.xlabel(x_column)
        plt.ylabel(y_column)
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)

    elif chart_type == 'pie':
        # Pie chart for distribution/proportions
        colors = plt.cm.Set3(range(len(x_data)))
        plt.pie(y_data, labels=x_data, autopct='%1.1f%%', startangle=90, colors=colors)
        plt.axis('equal')

    elif chart_type == 'scatter':
        plt.scatter(x_data, y_data, s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
        plt.xlabel(x_column)
        plt.ylabel(y_column)
        plt.grid(True, alpha=0.3)

    elif chart_type == 'grouped_bar' and group_column not in columns:
        # Pivot data for grouped bars
        groups = df[group_column].unique().to_list()
        x_unique = sorted(set(x_data))

        # Prepare data for each group
        group_data = {}
        for group in groups:
            group_df = df.filter(pl.col(group_column) == group)
            group_data[group] = []
            for x_val in x_unique:
                matching = group_df.filter(pl.col(x_column) == x_val)
                if len(matching) > 0:
                    group_data[group].append(matching[y_column][0])
                else:
                    group_data[group].append(0)

        # Plot grouped bars
        x_pos = range(len(x_unique))
        width = 0.8 / len(groups)

        for idx, (group, values) in enumerate(group_data.items()):
            offset = width * idx - (width * len(groups) / 2) + width / 2
            plt.bar([x + offset for x in x_pos], values, width, label=str(group))

        plt.xlabel(x_column)
        plt.ylabel(y_column)
        plt.xticks(x_pos, x_unique, rotation=45, ha='right')
        plt.legend(title=group_column)
        plt.grid(True, axis='y', alpha=0.3)

    elif (chart_type == 'grouped_bar' and group_column not in columns) or chart_type == 'bar':
        plt.bar(x_data, y_data, color='steelblue')
        plt.xlabel(x_column)
        plt.ylabel(y_column)
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, axis='y', alpha=0.3)
    else:
        raise ValueError("Error: Unknown chart type '{chart_type}'. Use: line, bar, pie, scatter, grouped_bar, or auto")

    plt.title(title)
    plt.tight_layout()

    # Save plot
    plt.savefig(wrapper.context.plot_path, dpi=150, bbox_inches='tight')
    plt.close()

    return wrapper.context.plot_path.absolute().as_posix()

def get_dynamic_instructions(wrapper: RunContextWrapper[DataContext], agent: Agent[DataContext]) -> str:
    context = wrapper.context
    # Get schema info for instructions
    schema = context.df.collect_schema()
    columns_info = ", ".join([f"{name} ({dtype})" for name, dtype in zip(schema.names(), schema.dtypes())])
    return f"""You are a data analysis assistant that helps users query CSV/Excel files using SQL.
The data has been loaded with these columns: {columns_info}

Your workflow:
1. When asked a question, generate appropriate SQL query using table name 'data'
2. Call execute_sql_query with your SQL
3. If the question asks for visualization, call create_visualization with appropriate chart type:
   - "line": For trends, evolution over time (sales trends, monthly progression)
   - "bar": For simple comparisons (top products, store performance)
   - "pie": For distribution, proportions, market share (% of sales by product)
   - "scatter": For correlations, relationships (price vs quantity, temperature vs sales)
   - "grouped_bar": For multi-factor comparisons (sales by product AND store)
   - "auto": Let the system decide (recommended)
4. Call format_final_answer with a clear explanation of the findings
5. After all tools complete, provide your final answer as plain text explaining what you found

Chart selection hints:
- Keywords like "share of", "distribution" → pie
- Keywords like "correlation", "relation between" → scatter
- Keywords like "by X and by Y" (multiple groupings) → grouped_bar
- Keywords like "evolution", "trend", "during" → line
- Simple comparisons → bar

Important SQL notes:
- Table name is always 'data'
- Use proper SQL syntax (SELECT, WHERE, GROUP BY, ORDER BY, etc.)
- For aggregations use SUM(), AVG(), COUNT(), etc.
- For time-based queries, ensure proper date filtering
- For date fields, try to respect the format used in the CSV file

Be concise and helpful. Respond in the language the question is written. Explain your findings clearly.
"""


def get_dataframe_from_file(data_path: Path) -> pl.LazyFrame:
    """
    Args:
        data_path: data file path

    Returns:
        Polars lazy dataframe
    """
    if data_path.suffix.lower() == '.csv':
        return pl.scan_csv(data_path)
    elif data_path.suffix.lower() in ['.xlsx', '.xls']:
        # For Excel, we need to read first then convert to lazy
        df_eager = pl.read_excel(data_path)
        return df_eager.lazy()
    else:
        raise ValueError("Unsupported file format. Use .csv, .xlsx, or .xls")


def analyze_data_file(question: str, data_file: DataFile) -> list[str | ImageFile | FileResponse]:
    """Answers questions asked in natural language, from CSV or Excel files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir = Path(temp_dir)
        result_path = temp_dir / 'result.csv'
        plot_path = temp_dir / 'plot.png'
        df = get_dataframe_from_file(Path(data_file))
        context = DataContext(df=df, result_path=result_path, plot_path=plot_path)

        agent = Agent[DataContext](
            name='CSV query analyzer',
            output_type=CSVResult,
            instructions=get_dynamic_instructions,
            tools=[analyse_query, execute_sql_query, create_visualization],
        )

        result = Runner.run_sync(agent, question, context=context)
        api_response = [result.final_output.answer]
        if result.final_output.plot:
            plot_bytes = plot_path.read_bytes()
            api_response.append(Image.open(io.BytesIO(plot_bytes)))
            api_response.append(FileResponse(data=plot_bytes, filename='plot.png'))

        return api_response


if __name__ == '__main__':
    run(analyze_data_file, port=8080)