def filter_grades(grades_dict, threshold):
    """
    Filters out and prints the names of students whose grades are greater
    than the given number.

    >>> filter_grades({'Abe': 100, 'Beth': 62, 'Cameron': 93, 'Debbie': 100}, 95)
    'Abe'
    'Debbie'
    >>> filter_grades({'Abe': 100, 'Beth': 62, 'Cameron': 93, 'Debbie': 100}, 62)
    'Abe'
    'Cameron'
    'Debbie'
    """
    for name, grade in grades_dict.items():
        if grade > threshold:
            print(f"'{name}'")
