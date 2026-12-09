# Source this file, then:
#   LD_LIBRARY_PATH=$(drop_ld_entries "$LD_LIBRARY_PATH" '^/lib64$|/compilers/lib$|/math_libs/')
# Removes every ':'-separated entry matching the extended regex; order of the rest is kept.
drop_ld_entries() {  # drop_ld_entries PATH_LIST EXTENDED_REGEX
    local entry out='' pattern=$2
    local IFS=:
    for entry in $1; do
        [[ -z $entry || $entry =~ $pattern ]] && continue
        out+=${out:+:}$entry
    done
    printf '%s' "$out"
}
