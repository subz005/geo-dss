from pipeline.tfidf import fit_corpus, topical_fit_score, keyword_relevance_scores


def test_topical_fit_score_is_bounded():
    documents = [
        "affordable dashcam with clear night vision recording",
        "cheap dashcam offering sharp night vision footage",
        "gourmet coffee beans roasted fresh daily",
    ]
    vectorizer, matrix = fit_corpus(documents)

    score = topical_fit_score(matrix[0], matrix[1:])
    assert 0.0 <= score <= 1.0


def test_topical_fit_score_higher_for_similar_competitive_set():
    similar_documents = [
        "affordable dashcam with clear night vision recording",
        "cheap dashcam offering sharp night vision footage",
    ]
    _, similar_matrix = fit_corpus(similar_documents)
    dashcam_vs_dashcam_score = topical_fit_score(similar_matrix[0], similar_matrix[1:])

    unrelated_documents = [
        "affordable dashcam with clear night vision recording",
        "gourmet coffee beans roasted fresh daily",
        "artisan pastries and specialty espresso drinks",
    ]
    _, unrelated_matrix = fit_corpus(unrelated_documents)
    dashcam_vs_cafes_score = topical_fit_score(unrelated_matrix[0], unrelated_matrix[1:])

    assert dashcam_vs_dashcam_score > dashcam_vs_cafes_score


def test_keyword_relevance_scores_zero_for_absent_keyword():
    documents = ["affordable dashcam with clear night vision recording"]
    vectorizer, matrix = fit_corpus(documents)

    scores = keyword_relevance_scores(vectorizer, matrix[0], keywords=["dashcam", "warranty"])

    assert scores["dashcam"] > 0.0
    assert scores["warranty"] == 0.0
