def sum_file_lines(filename):
    """
    Reads a file containing rows of comma-separated values and prints the
    sum of the numbers on each line.

    >>> import tempfile
    >>> with tempfile.NamedTemporaryFile('w+', delete=False) as f:
    ...     _ = f.write("1,2,3\\n4,5\\n10,20,30,40\\n")
    ...     _ = f.seek(0)
    ...     sum_file_lines(f.name)
    6.0
    9.0
    100.0
    """
    with open(filename, 'r') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            numbers = [float(val) for val in line.split(',')]
            print(sum(numbers))
