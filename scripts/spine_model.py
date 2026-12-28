#!/usr/bin/env python3
"""Turn a separate bald head and wig into registered geometry for spine_nine.py."""
import sys
sys.dont_write_bytecode=True
if __name__=='__main__':
    try:
        from nine_axis.head_model import main
        main()
    except (ImportError,ValueError,TypeError,KeyError,IndexError,ArithmeticError,OSError) as e:
        raise SystemExit("头模配准未完成。"+str(e))
