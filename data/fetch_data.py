"""Download the three public datasets from OpenML and check their MD5 sums.

  sick.arff         OpenML 38  (UCI thyroid disease, Garavan Institute and
                    J. R. Quinlan, 1987), md5 ee5cb4b7f41a5f44b0cd234f675ab492
  mammography.arff  OpenML 310 (Woods et al., 1993),
                    md5 5feded5bcc067a737ec94f50ad42e93a
  diabetes130.arff  OpenML 4541 (UCI Diabetes 130-US hospitals, Strack et
                    al., 2014; CC BY 4.0), md5 6608dee4fb68f6bdb8abdf4135d56330
"""
import hashlib
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {
    "sick.arff": ("https://www.openml.org/data/v1/download/38/sick.arff",
                  "ee5cb4b7f41a5f44b0cd234f675ab492"),
    "mammography.arff": ("https://www.openml.org/data/v1/download/52214/mammography.arff",
                         "5feded5bcc067a737ec94f50ad42e93a"),
    "diabetes130.arff": ("https://www.openml.org/data/v1/download/1798768",
                         "6608dee4fb68f6bdb8abdf4135d56330"),
}

for name, (url, md5) in FILES.items():
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        print("downloading", name)
        urllib.request.urlretrieve(url, path)
    got = hashlib.md5(open(path, "rb").read()).hexdigest()
    print(name, "ok" if got == md5 else f"MD5 MISMATCH {got} (expected {md5})")
