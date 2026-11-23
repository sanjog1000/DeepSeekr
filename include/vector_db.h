#pragma once
// Compatibility umbrella for code that still includes vector_db.h.
// The old GloVe-backed VectorDatabase has been replaced by the shared
// VectorRepository plus ANNManager architecture.
#include "vector/ann_manager.hpp"
#include "vector/vector_repository.hpp"

using VectorRepository = mse::VectorRepository;
using ANNManager = mse::ANNManager;
// Keeps the historic type name available for source trees that only need
// a vector/ANN manager object. The legacy loadGloVe/getDocumentEmbedding API
// is intentionally retired because embeddings now come from the transformer
// embedding service.
using VectorDatabase = mse::ANNManager;
